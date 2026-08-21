#!/usr/bin/env python
from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import logging
import os
import ssl
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image

from fastwam.datasets.lerobot.utils.normalizer import (
    SingleFieldLinearNormalizer,
    load_dataset_stats_from_json,
)
from fastwam.deployment.ws_protocol import (
    CAMERA_NAMES,
    EEF_NAMES,
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    ProtocolError,
    decode_json_message,
    encode_json_message,
    make_actions,
    unpack_observation,
    validate_hello,
)
from fastwam.utils.config_resolvers import register_default_resolvers


register_default_resolvers()
LOG = logging.getLogger("arx5_fastwam_ws_server")
DEFAULT_PROMPT_TEMPLATE = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)


def _strip_stats(stats: dict[str, Any], prefix: str = "global_") -> dict[str, Any]:
    result = {key.removeprefix(prefix): value for key, value in stats.items() if key.startswith(prefix)}
    if "mean" not in result or "std" not in result:
        raise KeyError(f"statistics do not contain {prefix}mean/{prefix}std")
    return result


def _load_text_context(cache_dir: str, prompt: str, context_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    path = Path(cache_dir) / f"{digest}.t5_len{context_len}.wan22ti2v5b.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"missing text embedding cache: {path}; run scripts/precompute_text_embeds.py first"
        )
    payload = torch.load(path, map_location="cpu")
    context = payload["context"].clone()
    mask = payload["mask"].bool()
    context[~mask] = 0.0
    return context, torch.ones_like(mask)


def decode_jpeg(image_bytes: bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            return np.asarray(image.convert("RGB"))
    except Exception as error:
        raise ProtocolError(f"failed to decode JPEG: {error}") from error


def build_robotwin_input(
    images: dict[str, np.ndarray],
    per_cam_hw: tuple[int, int] = (240, 320),
) -> torch.Tensor:
    if tuple(images) != CAMERA_NAMES:
        raise ProtocolError(f"camera order must be {CAMERA_NAMES}, got {tuple(images)}")
    tensors: list[torch.Tensor] = []
    for name in CAMERA_NAMES:
        image = np.asarray(images[name])
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ProtocolError(
                f"camera {name!r} must be HxWx3 uint8 RGB, got {image.shape} {image.dtype}"
            )
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0
        tensors.append(TF.resize(tensor, list(per_cam_hw), antialias=True))

    top = TF.resize(tensors[0], [256, 320], antialias=True)
    bottom_left = TF.resize(tensors[1], [128, 160], antialias=True)
    bottom_right = TF.resize(tensors[2], [128, 160], antialias=True)
    combined = torch.cat([top, torch.cat([bottom_left, bottom_right], dim=-1)], dim=-2)
    return (combined - 0.5) / 0.5


class X5FastWAM:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device(args.device)
        self.per_cam_hw = tuple(args.per_cam_hw)
        self.action_horizon = int(args.action_horizon)
        self.actions_per_chunk = int(args.actions_per_chunk)
        self.num_inference_steps = int(args.num_inference_steps)

        LOG.info("loading run config: %s", args.run_config)
        self.cfg = OmegaConf.load(args.run_config)
        model_cfg = self.cfg.model
        if "load_text_encoder" in model_cfg:
            model_cfg.load_text_encoder = False
        if "skip_dit_load_from_pretrain" in model_cfg:
            model_cfg.skip_dit_load_from_pretrain = True
        if "action_dit_pretrained_path" in model_cfg:
            model_cfg.action_dit_pretrained_path = None

        LOG.info("instantiating model on %s", self.device)
        self.model = instantiate(model_cfg, model_dtype=torch.bfloat16, device=str(self.device))
        self._load_checkpoint(Path(args.checkpoint))
        self.model.eval()

        data_cfg = self.cfg.data.train
        shape_meta = data_cfg.shape_meta
        action_meta = list(shape_meta.action)
        state_meta = list(shape_meta.state)
        if len(action_meta) != 1 or action_meta[0].key != "default":
            raise ValueError("X5 deployment requires one action field named 'default'")
        if len(state_meta) != 1 or state_meta[0].key != "default":
            raise ValueError("X5 deployment requires one state field named 'default'")
        if int(action_meta[0].raw_shape) != len(EEF_NAMES) or int(state_meta[0].raw_shape) != len(
            EEF_NAMES
        ):
            raise ValueError("X5 raw action/state dimensions must both be 7")
        self.action_transformed_dim = int(action_meta[0].shape)
        self.state_transformed_dim = int(state_meta[0].shape)
        merger = data_cfg.processor.action_state_merger
        self.action_target_dim = int(merger.action_target_dim)
        self.state_target_dim = int(merger.state_target_dim)
        if self.action_transformed_dim > self.action_target_dim:
            raise ValueError("transformed action dimension exceeds model action target dimension")
        if self.state_transformed_dim > self.state_target_dim:
            raise ValueError("transformed state dimension exceeds model state target dimension")

        stats = load_dataset_stats_from_json(args.stats)
        self.action_norm = SingleFieldLinearNormalizer(
            _strip_stats(stats["action"]["default"]), mode="z-score"
        )
        self.state_norm = SingleFieldLinearNormalizer(
            _strip_stats(stats["state"]["default"]), mode="z-score"
        )
        if self.action_norm.scale.numel() != self.action_transformed_dim:
            raise ValueError("action statistics dimension does not match transformed action dimension")
        if self.state_norm.scale.numel() != self.state_transformed_dim:
            raise ValueError("state statistics dimension does not match transformed state dimension")

        transforms_cfg = data_cfg.processor.get("action_state_transforms", None)
        self.action_state_transforms = list(instantiate(transforms_cfg)) if transforms_cfg else []
        if not self.action_state_transforms:
            raise ValueError("X5 config must define the Euler XYZ pose rotation transform")

        signature = inspect.signature(self.model.infer_action)
        self.needs_num_video_frames = "num_video_frames" in signature.parameters
        num_frames = int(data_cfg.num_frames)
        ratio = int(data_cfg.get("action_video_freq_ratio", 1))
        self.num_video_frames = (num_frames - 1) // ratio + 1

        self.prompt_contexts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for task in args.prompt:
            resolved = DEFAULT_PROMPT_TEMPLATE.format(task=task)
            context, mask = _load_text_context(args.text_cache, resolved, int(data_cfg.context_len))
            self.prompt_contexts[task] = (
                context.to(self.device, dtype=torch.bfloat16).unsqueeze(0),
                mask.to(self.device).unsqueeze(0),
            )
        if len(self.prompt_contexts) != len(args.prompt):
            raise ValueError("duplicate --prompt values are not allowed")

        if args.warmup:
            self._warmup()
        LOG.info(
            "model ready: prompts=%s horizon=%d chunk=%d target_dims=(state=%d, action=%d)",
            list(self.prompt_contexts),
            self.action_horizon,
            self.actions_per_chunk,
            self.state_target_dim,
            self.action_target_dim,
        )

    def _load_checkpoint(self, checkpoint: Path) -> None:
        lineage = checkpoint / "fastwam_lineage.json"
        if checkpoint.is_dir() and lineage.is_file():
            import json

            from peft import PeftModel

            metadata = json.loads(lineage.read_text())
            base_checkpoint = Path(metadata.get("base_checkpoint", ""))
            if not base_checkpoint.is_file():
                raise FileNotFoundError(f"LoRA base checkpoint not found: {base_checkpoint}")
            LOG.info("loading LoRA base checkpoint: %s", base_checkpoint)
            self.model.load_checkpoint(str(base_checkpoint))
            LOG.info("loading and merging LoRA adapter: %s", checkpoint)
            self.model = PeftModel.from_pretrained(self.model, str(checkpoint)).merge_and_unload()
        elif checkpoint.is_file():
            LOG.info("loading full checkpoint: %s", checkpoint)
            self.model.load_checkpoint(str(checkpoint))
        else:
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    def _infer(
        self,
        image: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "prompt": None,
            "input_image": image,
            "proprio": proprio,
            "action_horizon": self.action_horizon,
            "context": context,
            "context_mask": context_mask,
            "num_inference_steps": self.num_inference_steps,
        }
        if self.needs_num_video_frames:
            kwargs["num_video_frames"] = self.num_video_frames
        return self.model.infer_action(**kwargs)

    @torch.no_grad()
    def _warmup(self) -> None:
        LOG.info("running one CUDA/model warmup inference")
        image = torch.zeros(
            1, 3, 384, 320, device=self.device, dtype=torch.bfloat16
        )
        proprio = torch.zeros(
            1, self.state_target_dim, device=self.device, dtype=torch.bfloat16
        )
        context, mask = next(iter(self.prompt_contexts.values()))
        self._infer(image, proprio, context, mask)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _prepare_state(self, state: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
        raw = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        batch: dict[str, Any] = {"state": {"default": raw}}
        for transform in self.action_state_transforms:
            batch = transform.forward(batch)
        transformed = batch["state"]["default"]
        if transformed.shape != (1, self.state_transformed_dim):
            raise ValueError(f"unexpected transformed state shape: {tuple(transformed.shape)}")
        normalized = self.state_norm.forward(transformed)
        proprio = F.pad(normalized, (0, self.state_target_dim - normalized.shape[-1]))
        return proprio.to(self.device, dtype=torch.bfloat16), transformed

    def _postprocess_actions(
        self,
        normalized: torch.Tensor,
        transformed_state: torch.Tensor,
    ) -> torch.Tensor:
        if normalized.ndim != 2:
            raise ValueError(f"model action must be [H,D], got {tuple(normalized.shape)}")
        if normalized.shape[0] < self.actions_per_chunk:
            raise ValueError("model returned fewer actions than actions_per_chunk")
        if normalized.shape[1] < self.action_transformed_dim:
            raise ValueError("model action dimension is too small")
        normalized = normalized[:, : self.action_transformed_dim].detach().float().cpu()
        if not torch.isfinite(normalized).all():
            raise ValueError("model returned NaN or Inf")
        transformed_action = self.action_norm.backward(normalized).unsqueeze(0)
        batch: dict[str, Any] = {
            "action": {"default": transformed_action},
            "state": {"default": transformed_state.unsqueeze(1)},
        }
        for transform in reversed(self.action_state_transforms):
            batch = transform.backward(batch)
        action = batch["action"]["default"][0]
        if action.shape[1] != len(EEF_NAMES) or not torch.isfinite(action).all():
            raise ValueError(f"invalid postprocessed action shape/value: {tuple(action.shape)}")
        return action

    @torch.no_grad()
    def predict(
        self,
        state: list[float],
        images: dict[str, bytes],
        task: str,
    ) -> tuple[list[list[float]], float]:
        if task not in self.prompt_contexts:
            raise ProtocolError(f"task {task!r} was not preloaded; allowed={list(self.prompt_contexts)}")
        decoded = {name: decode_jpeg(images[name]) for name in CAMERA_NAMES}
        image = build_robotwin_input(decoded, self.per_cam_hw).unsqueeze(0)
        image = image.to(self.device, dtype=torch.bfloat16)
        proprio, transformed_state = self._prepare_state(state)
        context, context_mask = self.prompt_contexts[task]

        start = time.perf_counter()
        output = self._infer(image, proprio, context, context_mask)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        inference_ms = (time.perf_counter() - start) * 1000.0
        action = self._postprocess_actions(output["action"], transformed_state)
        chunk = action[: self.actions_per_chunk].tolist()
        return chunk, inference_ms


class WebSocketPolicyServer:
    def __init__(self, policy: X5FastWAM, args: argparse.Namespace):
        self.policy = policy
        self.args = args
        self.inference_lock = asyncio.Lock()

    async def handler(self, websocket: Any) -> None:
        peer = getattr(websocket, "remote_address", None)
        LOG.info("connection opened: %s", peer)
        try:
            hello_raw = await asyncio.wait_for(websocket.recv(), timeout=self.args.handshake_timeout)
            hello = decode_json_message(hello_raw, expected_type="hello")
            validate_hello(
                hello,
                fps=self.args.fps,
                actions_per_chunk=self.args.actions_per_chunk,
                token=self.args.token,
            )
            task = hello["task"]
            if task not in self.policy.prompt_contexts:
                raise ProtocolError(
                    f"task {task!r} was not preloaded; allowed={list(self.policy.prompt_contexts)}"
                )
            await websocket.send(
                encode_json_message(
                    {
                        "type": "hello_ack",
                        "protocol_version": PROTOCOL_VERSION,
                        "fps": self.args.fps,
                        "actions_per_chunk": self.args.actions_per_chunk,
                        "server_timestamp": time.time(),
                    }
                )
            )

            last_request_id = -1
            async for raw_message in websocket:
                if isinstance(raw_message, str):
                    message = decode_json_message(raw_message)
                    if message.get("type") == "ping":
                        await websocket.send(
                            encode_json_message(
                                {
                                    "type": "pong",
                                    "protocol_version": PROTOCOL_VERSION,
                                    "server_timestamp": time.time(),
                                }
                            )
                        )
                        continue
                    raise ProtocolError("only ping JSON or binary observations are accepted")

                header, images = unpack_observation(raw_message)
                request_id = int(header["request_id"])
                if request_id <= last_request_id:
                    raise ProtocolError(
                        f"request_id must increase: previous={last_request_id}, current={request_id}"
                    )
                if header["task"] != task:
                    raise ProtocolError("task cannot change within a connection")
                last_request_id = request_id
                queue_start = time.perf_counter()
                async with self.inference_lock:
                    actions, inference_ms = await asyncio.to_thread(
                        self.policy.predict,
                        header["state"],
                        images,
                        task,
                    )
                response = make_actions(
                    request_id=request_id,
                    observation_timestep=int(header["timestep"]),
                    actions=actions,
                    inference_ms=inference_ms,
                    server_timestamp=time.time(),
                )
                await websocket.send(encode_json_message(response))
                LOG.info(
                    "peer=%s req=%d step=%d age=%.0fms infer=%.0fms total=%.0fms",
                    peer,
                    request_id,
                    header["timestep"],
                    (time.time() - float(header["timestamp"])) * 1000.0,
                    inference_ms,
                    (time.perf_counter() - queue_start) * 1000.0,
                )
        except ProtocolError as error:
            LOG.warning("protocol error from %s: %s", peer, error)
            if getattr(websocket, "state", None) is not None:
                await websocket.close(code=1008, reason=str(error)[:120])
        except asyncio.TimeoutError:
            LOG.warning("handshake timeout from %s", peer)
            await websocket.close(code=1008, reason="handshake timeout")
        except Exception:
            LOG.exception("connection failed: %s", peer)
            try:
                await websocket.close(code=1011, reason="server error")
            except Exception:
                pass
        finally:
            LOG.info("connection closed: %s", peer)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve FastWAM ARX5 inference over WebSocket.")
    parser.add_argument("--run-config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--text-cache", required=True)
    parser.add_argument("--prompt", required=True, nargs="+")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--actions-per-chunk", type=int, default=16)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--per-cam-hw", type=int, nargs=2, default=(240, 320))
    parser.add_argument("--token", default=os.environ.get("FASTWAM_WS_TOKEN"))
    parser.add_argument("--ssl-cert")
    parser.add_argument("--ssl-key")
    parser.add_argument("--handshake-timeout", type=float, default=10.0)
    parser.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    if args.fps <= 0 or args.actions_per_chunk <= 0 or args.action_horizon <= 0:
        parser.error("fps, actions-per-chunk, and action-horizon must be positive")
    if args.actions_per_chunk > args.action_horizon:
        parser.error("actions-per-chunk cannot exceed action-horizon")
    if bool(args.ssl_cert) != bool(args.ssl_key):
        parser.error("--ssl-cert and --ssl-key must be provided together")
    return args


def make_ssl_context(args: argparse.Namespace) -> ssl.SSLContext | None:
    if not args.ssl_cert:
        return None
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(args.ssl_cert, args.ssl_key)
    return context


async def run_server(args: argparse.Namespace) -> None:
    try:
        from websockets.asyncio.server import serve
    except ImportError as error:
        raise RuntimeError("install deployment dependencies: pip install -e '.[deployment-server]'") from error

    policy = X5FastWAM(args)
    server = WebSocketPolicyServer(policy, args)
    ssl_context = make_ssl_context(args)
    scheme = "wss" if ssl_context else "ws"
    async with serve(
        server.handler,
        args.host,
        args.port,
        ssl=ssl_context,
        max_size=MAX_MESSAGE_BYTES,
        compression=None,
        ping_interval=20,
        ping_timeout=20,
        close_timeout=5,
    ):
        LOG.info("ARX5 FastWAM server listening on %s://%s:%d", scheme, args.host, args.port)
        await asyncio.Future()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        asyncio.run(run_server(args))
    except KeyboardInterrupt:
        LOG.info("server stopped")


if __name__ == "__main__":
    main()
