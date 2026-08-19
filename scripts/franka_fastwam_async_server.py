#!/usr/bin/env python
"""FastWAM async inference server for Franka (FR3) — drop-in compatible with
lerobot.async_inference.robot_client / the franka_ros_joint ROS2 client.

It implements the AsyncInference gRPC service from
  /m2v_intern/tujiahang/Projects/lerobot/src/lerobot/transport/services.proto
so the existing lerobot async client + ws_tcp_tunnel can be reused without any
code change on the robot (Franka) side.

This is the joint-space Franka counterpart of ``fastwam_async_server.py`` (which
targets so-arm101). The inference path is identical — RobotWin 384x320 image
layout, z-scored proprio right-padded to the model target dim, diffusion, then
inverse z-score — the only differences are the defaults:

  * 8 motor keys (7 FR3 joints + gripper) instead of 6 so-arm101 joints;
  * camera keys ``camera1``/``camera2`` (Franka robot observation keys) instead
    of ``front``/``wrist``;
  * fps=30 (Franka training and control rate).

The merged target dim (Franka=16) and ``n_motors``=len(motor_keys)=8 are read
from the run-config / motor-keys automatically, so no code change is needed.

RPC summary:
  Ready                       -> Empty                (health check)
  SendPolicyInstructions(...) -> PolicySetupAck       (protocol v2; model loaded at startup)
  SendObservations(stream)    -> Empty                (cache latest TimedObservation)
  GetActions(Empty)           -> Actions(pickle list[TimedAction])

Usage on KML:

  python scripts/franka_fastwam_async_server.py \\
      --run-config runs/frank3_finetune/<RUN>/config.yaml \\
      --checkpoint runs/frank3_finetune/<RUN>/checkpoints/weights/step_NNNNNN.pt \\
      --stats      runs/frank3_finetune/<RUN>/dataset_stats.json \\
      --text-cache data/text_embeds_cache/frank3 \\
      --prompt     "Stack three paper cups." \\
      --port 15173 \\
      --action-horizon 32 --actions-per-chunk 16 --fps 30 \\
      --cam-keys camera1 camera2

Then on KML run the WebSocket tunnel server (already in the lerobot repo):
  python /m2v_intern/tujiahang/Projects/lerobot/tools/ws_tcp_tunnel.py server \\
      --listen-port 15174 --target-port 15173

And on the Franka host run the joint-space async client:
  python /m2v_intern/tujiahang/Projects/lerobot/tools/ws_tcp_tunnel.py client \\
      --listen-port 8080 --ws-url ws://kml-dtmachine-XXXXX.../ws

  python -m lerobot_robot_franka_ros.joint_ros2_client \\
      --robot.type=franka_ros_joint --robot.dry_run=false \\
      --server_address=127.0.0.1:8080 \\
      --policy_type=act --pretrained_name_or_path=/dummy \\
      --actions_per_chunk=16 --chunk_size_threshold=0.6 \\
      --aggregate_fn_name=latest_only --fps=30
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import logging
import os
import pickle
import re
import sys
import threading
import time
import types
from concurrent import futures
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import grpc
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from hydra.utils import instantiate
from omegaconf import OmegaConf

# ---- locate sibling repos -----------------------------------------------------
FASTWAM_ROOT = Path(os.environ.get("FASTWAM_ROOT", "/m2v_intern/genghaotian/FastWAM")).resolve()
LEROBOT_SRC = Path(os.environ.get("LEROBOT_SRC", "/m2v_intern/tujiahang/Projects/lerobot/src")).resolve()

if str(FASTWAM_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(FASTWAM_ROOT / "src"))


# ---- load lerobot transport submodules directly (avoid pulling in the entire
#      lerobot package, which has heavy deps the fastwam env does not ship) ----
def _load_file_as_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# bare packages so the loaded submodules can resolve "from lerobot.transport import ..."
for pkg in ("lerobot", "lerobot.transport"):
    sys.modules.setdefault(pkg, types.ModuleType(pkg))

services_pb2 = _load_file_as_module(
    "lerobot.transport.services_pb2", LEROBOT_SRC / "lerobot/transport/services_pb2.py"
)
services_pb2_grpc = _load_file_as_module(
    "lerobot.transport.services_pb2_grpc",
    LEROBOT_SRC / "lerobot/transport/services_pb2_grpc.py",
)

if not hasattr(services_pb2, "PolicySetupAck"):
    raise RuntimeError(
        f"LeRobot protobuf at {LEROBOT_SRC} is not async protocol v2; "
        "copy the synchronized LeRobot src tree and set LEROBOT_SRC"
    )


# Inline copy of lerobot.transport.utils.receive_bytes_in_chunks to avoid pulling
# in the rest of the lerobot package. Protocol mirrors send_bytes_in_chunks on
# the client side: TRANSFER_BEGIN clears the buffer, TRANSFER_END flushes it.
_TRANSFER_BEGIN = services_pb2.TransferState.TRANSFER_BEGIN  # type: ignore[attr-defined]
_TRANSFER_MIDDLE = services_pb2.TransferState.TRANSFER_MIDDLE  # type: ignore[attr-defined]
_TRANSFER_END = services_pb2.TransferState.TRANSFER_END  # type: ignore[attr-defined]


def receive_bytes_in_chunks(iterator, queue, shutdown_event, log_prefix: str = ""):
    import io  # local import to avoid polluting module-level namespace
    buf = io.BytesIO()
    for item in iterator:
        if shutdown_event.is_set():
            return None
        if item.transfer_state == _TRANSFER_BEGIN:
            buf.seek(0)
            buf.truncate(0)
            buf.write(item.data)
        elif item.transfer_state == _TRANSFER_MIDDLE:
            buf.write(item.data)
        elif item.transfer_state == _TRANSFER_END:
            buf.write(item.data)
            data = buf.getvalue()
            buf.seek(0)
            buf.truncate(0)
            if queue is not None:
                queue.put(data)
            else:
                return data
        else:
            raise ValueError(f"unknown transfer_state {item.transfer_state}")
    return None


# ---- pickle-compatible TimedObservation/TimedAction -------------------------
# robot_client pickles instances of lerobot.async_inference.helpers.{TimedObservation,
# TimedAction}. We register a minimal fake module under the same qualified name so
# `pickle.loads` succeeds without importing the heavy real helpers module.
Action = torch.Tensor
RawObservation = dict[str, Any]


@dataclass
class TimedData:
    timestamp: float
    timestep: int

    def get_timestamp(self):
        return self.timestamp

    def get_timestep(self):
        return self.timestep


@dataclass
class TimedAction(TimedData):
    action: Action
    server_send_timestamp: float | None = None

    def get_action(self):
        return self.action


@dataclass
class TimedObservation(TimedData):
    observation: RawObservation
    must_go: bool = False
    client_send_timestamp: float | None = None
    request_id: str | None = None

    def get_observation(self):
        return self.observation


_fake_helpers = types.ModuleType("lerobot.async_inference.helpers")
_fake_helpers.TimedData = TimedData
_fake_helpers.TimedAction = TimedAction
_fake_helpers.TimedObservation = TimedObservation
sys.modules.setdefault("lerobot.async_inference", types.ModuleType("lerobot.async_inference"))
sys.modules["lerobot.async_inference.helpers"] = _fake_helpers
# patch the qualified module so pickle's import machinery finds our classes
for _cls in (TimedData, TimedAction, TimedObservation):
    _cls.__module__ = "lerobot.async_inference.helpers"


# FastWAM utilities
from fastwam.datasets.lerobot.utils.normalizer import (  # noqa: E402
    SingleFieldLinearNormalizer,
    load_dataset_stats_from_json,
)
from fastwam.utils.config_resolvers import register_default_resolvers  # noqa: E402

register_default_resolvers()

LOG = logging.getLogger("franka_fastwam_async_server")

# Mirror training: robot_video_dataset wraps `task` with this template before hashing.
DEFAULT_PROMPT_TEMPLATE = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)


# ---- helpers ------------------------------------------------------------------
def _load_text_context(cache_dir: str, prompt: str, context_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    path = Path(cache_dir) / f"{hashed}.t5_len{context_len}.wan22ti2v5b.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing text-embedding cache: {path}\n"
            f"Run scripts/precompute_text_embeds.py with this prompt first."
        )
    payload = torch.load(path, map_location="cpu")
    context = payload["context"]
    mask = payload["mask"].bool()
    # Match training (RobotVideoDataset._get): zero the padded-token embeddings and
    # attend to ALL positions. The cache stores the RAW T5 output (mask has ~22/128
    # True, padded embeddings are non-zero); feeding that raw mask shifts the text
    # cross-attention distribution and collapses generation to noise.
    context = context.clone()
    context[~mask] = 0.0
    mask = torch.ones_like(mask)
    return context, mask


def _state_to_proprio(state_raw: torch.Tensor, norm: SingleFieldLinearNormalizer, target_dim: int) -> torch.Tensor:
    """Raw N-D state -> [1, target_dim] z-scored then right zero-padded.

    Matches training order in FastWAMProcessor: normalizer.forward first (on the
    raw dims), then ConcatLeftAlign right-pads zeros up to target_dim.
    """
    z = norm.forward(state_raw.float())                    # [N]
    z = F.pad(z, (0, target_dim - z.shape[-1]))            # [target_dim]
    return z.unsqueeze(0)                                  # [1, target_dim]


def _action_to_raw(
    a_norm: torch.Tensor, norm: SingleFieldLinearNormalizer, n_keep: int
) -> torch.Tensor:
    """[H, target_dim] z-scored action -> [H, n_keep] in raw scale.

    Matches training inverse order: merger.backward (slice first n_keep dims) then
    normalizer.backward (inverse z-score on n_keep dims).
    """
    a = a_norm[:, :n_keep].float()
    return norm.backward(a)


def _save_uint8_image(img: np.ndarray, path: Path) -> None:
    """Save HxWxC uint8 RGB array to PNG (using PIL)."""
    from PIL import Image
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError(f"unexpected raw image shape {img.shape}")
    if img.shape[2] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGB").save(path)


def _save_normalized_tensor(t: torch.Tensor, path: Path) -> None:
    """Save a [3, H, W] tensor in [-1, 1] back to a PNG (un-normalize first)."""
    from PIL import Image
    if t.ndim != 3 or t.shape[0] != 3:
        raise ValueError(f"expected [3, H, W], got {tuple(t.shape)}")
    arr = (t.detach().float().cpu() * 0.5 + 0.5).clamp(0.0, 1.0).mul(255.0)
    arr = arr.byte().permute(1, 2, 0).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def _save_unit_tensor(t: torch.Tensor, path: Path) -> None:
    """Save a [3, H, W] tensor in [0, 1] (pre-normalize) to a PNG."""
    from PIL import Image
    if t.ndim != 3 or t.shape[0] != 3:
        raise ValueError(f"expected [3, H, W], got {tuple(t.shape)}")
    arr = t.detach().float().cpu().clamp(0.0, 1.0).mul(255.0)
    arr = arr.byte().permute(1, 2, 0).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def _sanitize_checkpoint_tag(checkpoint: str | None, max_segments: int = 4) -> str:
    """Build a filesystem-safe tag from a checkpoint path to append to the dump dir.

    Uses the last `max_segments` path components (dropping the extension) joined by
    '_', e.g. ".../<run>/checkpoints/weights/step_012000.pt" ->
    "<run>_checkpoints_weights_step_012000". Returns "" if checkpoint is falsy.
    """
    if not checkpoint:
        return ""
    p = Path(str(checkpoint))
    parts = list(p.with_suffix("").parts)
    parts = [seg for seg in parts if seg not in ("", "/", ".")]
    tail = parts[-max_segments:] if len(parts) > max_segments else parts
    tag = "_".join(tail)
    return re.sub(r"[^0-9A-Za-z._-]+", "_", tag).strip("_")


def _save_video_frames(frames, path: Path, fps: int) -> None:
    """Save a list of PIL.Image frames as mp4 (via imageio if available) else gif.

    `frames` is the list returned by FastWAM._decode_latents (list[PIL.Image]).
    """
    import numpy as _np
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        return
    try:
        import imageio.v2 as imageio  # type: ignore
        mp4_path = path.with_suffix(".mp4")
        with imageio.get_writer(mp4_path, fps=fps, macro_block_size=1) as writer:
            for fr in frames:
                writer.append_data(_np.asarray(fr.convert("RGB")))
        return
    except Exception:  # noqa: BLE001 - fall back to gif (PIL-only)
        gif_path = path.with_suffix(".gif")
        duration = max(1.0 / float(fps), 0.001)
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(duration * 1000),
            loop=0,
        )


# ---- servicer -----------------------------------------------------------------
class FastWAMServicer(services_pb2_grpc.AsyncInferenceServicer):
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device(args.device)
        self.shutdown_event = threading.Event()
        self.lock = threading.Lock()
        self.last_obs: TimedObservation | None = None
        self._diagnose_count = 0
        self._last_predicted_obs_step: int | None = None
        self._stale_obs_count = 0
        self.dump_dir_root: Path | None = (
            Path(args.dump_images_dir) if args.dump_images_dir else None
        )
        self.dump_dir: Path | None = None
        if self.dump_dir_root is not None:
            # Append a startup timestamp plus a checkpoint tag so re-runs / different
            # checkpoints do not overwrite each other's dumps.
            run_tag = time.strftime("%Y%m%d_%H%M%S")
            ckpt_tag = _sanitize_checkpoint_tag(args.checkpoint)
            if ckpt_tag:
                run_tag = f"{run_tag}_{ckpt_tag}"
            self.dump_dir_root = self.dump_dir_root / f"run_{run_tag}"
            self.dump_dir_root.mkdir(parents=True, exist_ok=True)
            # Persist server-side launch args once per run, alongside the per-session subdirs.
            import json
            (self.dump_dir_root / "server_args.json").write_text(
                json.dumps(vars(args), indent=2, default=str)
            )
            # First (default) session subdir; rotated on each SendPolicyInstructions.
            self._session_idx = 0
            self.dump_dir = self.dump_dir_root / f"session_{self._session_idx:03d}"
            self.dump_dir.mkdir(parents=True, exist_ok=True)
            LOG.info("Image dump enabled -> %s", self.dump_dir)

        LOG.info("Loading cfg from %s", args.run_config)
        cfg = OmegaConf.load(args.run_config)
        # avoid loading text encoder / pretrained dit during instantiation
        if "model" in cfg:
            if "load_text_encoder" in cfg.model:
                cfg.model.load_text_encoder = False
            if "skip_dit_load_from_pretrain" in cfg.model:
                cfg.model.skip_dit_load_from_pretrain = True
            if "action_dit_pretrained_path" in cfg.model:
                cfg.model.action_dit_pretrained_path = None

        LOG.info("Instantiating model on %s ...", self.device)
        self.model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=str(self.device))

        ckpt_path = Path(args.checkpoint)
        lineage_file = ckpt_path / "fastwam_lineage.json" if ckpt_path.is_dir() else None
        is_adapter = ckpt_path.is_dir() and lineage_file.exists()

        if is_adapter:
            # LoRA adapter: load base weights first, then wrap with PEFT adapter.
            import json as _json
            from fastwam.peft_utils import is_peft_model, unwrap_fastwam_model
            lineage = _json.loads(lineage_file.read_text())
            base_ckpt = lineage.get("base_checkpoint")
            if not base_ckpt or not Path(base_ckpt).is_file():
                raise FileNotFoundError(
                    f"LoRA lineage 'base_checkpoint' not found: {base_ckpt}")
            LOG.info("Loading LoRA base weights: %s", base_ckpt)
            self.model.load_checkpoint(base_ckpt)
            LOG.info("Loading LoRA adapter: %s", ckpt_path)
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(ckpt_path))
            # Merge adapter into base for zero-overhead inference (no extra matmul).
            self.model = self.model.merge_and_unload()
            LOG.info("LoRA adapter merged into base weights for inference.")
        else:
            # Full weights: load .pt directly.
            LOG.info("Loading weights: %s", args.checkpoint)
            self.model.load_checkpoint(args.checkpoint)
        self.model.eval()

        LOG.info("Loading dataset stats: %s", args.stats)
        stats = load_dataset_stats_from_json(args.stats)
        # configs/data/frank3.yaml defines a single "default" key for action and state.
        if "default" not in stats["action"] or "default" not in stats["state"]:
            raise KeyError(
                f"Expected 'default' key in dataset stats; got "
                f"action={list(stats['action'])} state={list(stats['state'])}"
            )
        # Stats are stored with 'global_'/'stepwise_' prefixes; SingleFieldLinearNormalizer
        # expects keys without prefix. Use 'global_' for both state and action (matches
        # the training-time config: use_stepwise_action_norm=False in frank3.yaml).
        def _strip(d, prefix="global_"):
            return {k.removeprefix(prefix): v for k, v in d.items() if k.startswith(prefix)}

        self.action_norm = SingleFieldLinearNormalizer(_strip(stats["action"]["default"]), mode="z-score")
        self.state_norm = SingleFieldLinearNormalizer(_strip(stats["state"]["default"]), mode="z-score")
        # Read merged target dims from the run config when available (Franka=16).
        merger = cfg.data.train.processor.action_state_merger
        self.action_target_dim = int(merger.get("action_target_dim", 16))
        self.state_target_dim = int(merger.get("state_target_dim", 16))

        # Instantiate action_state_transforms from config (e.g. RelativeJointTransform
        # for delta qpos). These run *before* normalization in training (forward),
        # and must be inverted *after* denormalization in inference (backward).
        self.action_state_transforms = None
        transforms_cfg = cfg.data.train.processor.get("action_state_transforms", None)
        if transforms_cfg is not None:
            self.action_state_transforms = instantiate(transforms_cfg)
            LOG.info("Loaded action_state_transforms: %s", self.action_state_transforms)

        # Detect whether the loaded model needs `num_video_frames` (joint / idm variants).
        # Vanilla fastwam.infer_action does not take this argument; joint / idm do.
        import inspect
        sig = inspect.signature(self.model.infer_action)
        self.needs_num_video_frames = "num_video_frames" in sig.parameters
        # IMPORTANT: training samples the video by `action_video_freq_ratio` (see
        # RobotVideoDataset.video_sample_indices = range(0, num_frames, ratio)), so the
        # video actually fed to the model has T_video = (num_frames-1)//ratio + 1 frames,
        # NOT num_frames. infer_* must use this sampled count to match training latent_t.
        self.num_frames = int(cfg.data.train.num_frames)
        self.action_video_freq_ratio = int(cfg.data.train.get("action_video_freq_ratio", 1))
        self.num_video_frames_effective = (
            (self.num_frames - 1) // self.action_video_freq_ratio + 1
        )
        if self.needs_num_video_frames:
            self.num_video_frames = self.num_video_frames_effective
            LOG.info(
                "Model %s takes `num_video_frames`; using %d "
                "(= (num_frames=%d - 1)//ratio=%d + 1) to match training video sampling.",
                type(self.model).__name__, self.num_video_frames,
                self.num_frames, self.action_video_freq_ratio,
            )
        else:
            self.num_video_frames = None

        # Pre-load text embeddings for ALL prompts (support multi-task inference).
        # --prompt accepts one or more task strings; each is resolved with the
        # training-time DEFAULT_PROMPT_TEMPLATE and loaded from the text cache.
        # At inference time, the client's per-observation "task" field selects which
        # context to use, so one server can serve multiple tasks without restart.
        self.prompt_contexts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        prompts = list(args.prompt)
        LOG.info("Loading text embedding cache for %d prompt(s): %s", len(prompts), prompts)
        for p in prompts:
            prompt_str = DEFAULT_PROMPT_TEMPLATE.format(task=p)
            LOG.info("  resolved prompt: %r", prompt_str)
            ctx, mask = _load_text_context(args.text_cache, prompt_str, context_len=128)
            self.prompt_contexts[p] = (
                ctx.to(self.device, dtype=torch.bfloat16).unsqueeze(0),  # [1, L, D]
                mask.to(self.device).unsqueeze(0),                        # [1, L]
            )
        # Default context = first prompt (used before client sends a task field).
        self._active_prompt = prompts[0]
        self.context, self.context_mask = self.prompt_contexts[self._active_prompt]

        # Fallback for unmatched client tasks: a FIXED random gaussian text embedding
        # (scaled to the real T5 context, mask all-ones) used to ablate text conditioning.
        _g = torch.Generator(device="cpu").manual_seed(0)
        _ref = self.context
        _valid = _ref[_ref != 0].float()
        _std = float(_valid.std()) if _valid.numel() > 1 else 1.0
        self._random_context = (
            torch.randn(tuple(_ref.shape), generator=_g).to(device=self.device, dtype=_ref.dtype) * _std
        )
        self._random_context_mask = torch.ones_like(self.context_mask)

        self.per_cam_hw = tuple(args.per_cam_hw)
        self.cam_keys = list(args.cam_keys)
        self.motor_keys = list(args.motor_keys)
        self.action_horizon = int(args.action_horizon)
        self.actions_per_chunk = int(args.actions_per_chunk)
        self.fps = int(args.fps)
        self.num_inference_steps = int(args.num_inference_steps)
        self.n_motors = len(self.motor_keys)

        # Optional video dumping: run infer_joint (video+action) instead of infer_action.
        self.dump_video = bool(args.dump_video)
        self.dump_video_every = max(int(args.dump_video_every), 1)
        # The sampled video has an effective framerate of fps / action_video_freq_ratio
        # (training keeps every `ratio`-th frame). Use it so playback matches real time.
        effective_video_fps = max(self.fps / max(self.action_video_freq_ratio, 1), 1.0)
        self.dump_video_fps = (
            int(args.dump_video_fps) if args.dump_video_fps else int(round(effective_video_fps))
        )
        self._get_actions_count = 0
        # Non-joint (vanilla) models: action still uses infer_action; video is produced
        # by a SEPARATE infer_joint pass purely for dumping (not used for control).
        self.dump_video_needs_separate_pass = False
        if self.dump_video:
            if self.dump_dir is None:
                raise ValueError("--dump-video requires --dump-images-dir to be set.")
            if not hasattr(self.model, "infer_joint"):
                raise ValueError("--dump-video requires the model to implement `infer_joint`.")
            self.dump_video_needs_separate_pass = not self.needs_num_video_frames
            LOG.warning(
                "--dump-video enabled: running full video diffusion + VAE decode every %d call(s). "
                "This is significantly slower and intended for debugging only.",
                self.dump_video_every,
            )

        LOG.info(
            "Ready. cam_keys=%s motor_keys=%s action_horizon=%d actions_per_chunk=%d fps=%d "
            "state_target_dim=%d action_target_dim=%d",
            self.cam_keys, self.motor_keys, self.action_horizon, self.actions_per_chunk, self.fps,
            self.state_target_dim, self.action_target_dim,
        )

    # ---- RPCs ----
    def Ready(self, request, context):  # noqa: N802
        return services_pb2.Empty()

    def SendPolicyInstructions(self, request, context):  # noqa: N802
        # A new client session invalidates any cached observation from an older run.
        with self.lock:
            self.last_obs = None
            if self.dump_dir_root is not None:
                self._session_idx += 1
                self.dump_dir = self.dump_dir_root / f"session_{self._session_idx:03d}"
                self.dump_dir.mkdir(parents=True, exist_ok=True)
                LOG.info("New session, dumping to %s", self.dump_dir)

        raw = bytes(request.data)
        if self.dump_dir is not None:
            try:
                (self.dump_dir / "client_policy_setup.pkl").write_bytes(raw)
            except Exception as error:  # noqa: BLE001
                LOG.warning("Failed to write client_policy_setup.pkl: %s", error)

        # Decode without importing the full LeRobot package. The fabricated
        # classes preserve dataclass state while keeping this server ROS-free.
        try:
            import io, json, pickle as _pkl

            class _Stub:
                def __init__(self, *args, **kwargs):
                    self.__dict__.update(kwargs)
                    if args:
                        self.__dict__["_args"] = args

                def __setstate__(self, state):
                    if isinstance(state, dict):
                        self.__dict__.update(state)
                    else:
                        self.__dict__["_state"] = state

            class _PermissiveUnpickler(_pkl.Unpickler):
                def find_class(self, module, name):
                    try:
                        return super().find_class(module, name)
                    except Exception:
                        return type(name, (_Stub,), {"__module__": module})

            cfg = _PermissiveUnpickler(io.BytesIO(raw)).load()
            fields = {
                key: getattr(cfg, key)
                for key in (
                    "policy_type",
                    "pretrained_name_or_path",
                    "actions_per_chunk",
                    "device",
                    "rename_map",
                    "lerobot_features",
                    "protocol_version",
                    "fps",
                    "task",
                    "single_task",
                    "instruction",
                    "prompt",
                )
                if hasattr(cfg, key)
            }
            if self.dump_dir is not None:
                try:
                    (self.dump_dir / "client_policy_setup.json").write_text(
                        json.dumps(fields, indent=2, default=lambda value: getattr(value, "__dict__", str(value)))
                    )
                except Exception as error:  # noqa: BLE001
                    LOG.warning("Failed to write client_policy_setup.json: %s", error)
            LOG.info("Client policy setup: %s", fields)
        except Exception as error:  # noqa: BLE001
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"Could not decode PolicySetup: {error}")

        protocol_version = getattr(cfg, "protocol_version", None)
        client_fps = getattr(cfg, "fps", None)
        client_actions_per_chunk = getattr(cfg, "actions_per_chunk", None)
        if protocol_version != 2:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "Franka client/server async protocol mismatch: "
                f"server=2, client={protocol_version}; synchronize both checkouts",
            )
        if client_fps is None or int(client_fps) != self.fps:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"Franka client/server fps mismatch: server={self.fps}, client={client_fps}",
            )
        if client_actions_per_chunk is not None and int(client_actions_per_chunk) != self.actions_per_chunk:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "Franka client/server actions_per_chunk mismatch: "
                f"server={self.actions_per_chunk}, client={client_actions_per_chunk}",
            )

        LOG.info("SendPolicyInstructions: protocol v2 session accepted.")
        return services_pb2.PolicySetupAck(
            protocol_version=2,
            fps=self.fps,
            policy_type="act",
            actions_per_chunk=self.actions_per_chunk,
        )

    def SendObservations(self, request_iterator, context):  # noqa: N802
        try:
            buf = receive_bytes_in_chunks(request_iterator, None, self.shutdown_event, "")
            obs: TimedObservation = pickle.loads(buf)  # nosec
            with self.lock:
                self.last_obs = obs
            LOG.debug("obs step=%d t=%.3f", obs.get_timestep(), obs.get_timestamp())
        except grpc.RpcError as e:
            # Client closed/cancelled the streaming RPC (reconnect, timeout, shutdown, ...).
            # This is normal and recoverable: a new SendObservations stream will follow.
            LOG.debug("SendObservations stream closed by peer: %s", e)
        except Exception:
            LOG.exception("SendObservations failed")
        return services_pb2.Empty()

    def GetActions(self, request, context):  # noqa: N802
        with self.lock:
            obs = self.last_obs
            self.last_obs = None
        if obs is None:
            # Return an *empty* Actions message (data=b""). robot_client treats
            # `len(actions_chunk.data) == 0` as "no result yet, retry next loop",
            # which keeps `action_chunk_size` undefined until we have a real chunk.
            return services_pb2.Actions(data=b"")
        try:
            chunk = self._predict(obs)
            self._get_actions_count += 1
            if not chunk:
                return services_pb2.Actions(data=b"")
            return services_pb2.Actions(data=pickle.dumps(chunk))
        except Exception as error:
            LOG.exception("GetActions: inference failed")
            context.abort(grpc.StatusCode.INTERNAL, f"FastWAM inference failed: {error}")

    # ---- inference ----
    @torch.no_grad()
    def _predict(self, obs: TimedObservation) -> list[TimedAction]:
        raw = obs.get_observation()
        verbose = self.args.diagnose_n is not None and self._diagnose_count < self.args.diagnose_n
        dump = self.dump_dir is not None
        if verbose:
            self._diagnose_count += 1
            LOG.info("---- diagnose call #%d ----", self._diagnose_count)
            LOG.info("obs keys (%d): %s", len(raw), sorted(raw.keys()))
            LOG.info("obs ts=%.3f step=%d", obs.get_timestamp(), obs.get_timestep())

        step = obs.get_timestep()
        ts = obs.get_timestamp()

        # 1) proprio
        try:
            vec = [float(raw[k]) for k in self.motor_keys]
        except KeyError as e:
            raise KeyError(
                f"Motor key {e} missing from observation; got keys={list(raw)}"
            ) from None
        state_raw = torch.tensor(vec, dtype=torch.float32)

        # 1b) task: switch text context if the client sent a "task" field matching a
        # known prompt. Falls back to the default (first) prompt if unknown/absent.
        obs_task = raw.get("task", None)
        if obs_task:
            if obs_task in self.prompt_contexts:
                if obs_task != self._active_prompt:
                    self._active_prompt = obs_task
                    self.context, self.context_mask = self.prompt_contexts[obs_task]
                    LOG.info("Prompt matched: switched to %r", obs_task)
                else:
                    LOG.info("Prompt matched (already active): %r", obs_task)
            else:
                self._active_prompt = "<random-embed>"
                self.context = self._random_context
                self.context_mask = self._random_context_mask
                LOG.warning(
                    "Client task %r matched no preloaded prompt %s; using a RANDOM gaussian "
                    "text embedding (text-conditioning ablation).",
                    obs_task, list(self.prompt_contexts.keys()))
        if dump and obs_task != getattr(self, "_last_dumped_prompt", None):
            self._last_dumped_prompt = obs_task
            try:
                import json as _json
                (self.dump_dir / "client_prompt.json").write_text(_json.dumps({
                    "obs_task": obs_task,
                    "matched": bool(obs_task in self.prompt_contexts),
                    "active_prompt": self._active_prompt,
                    "resolved_context": ("<random gaussian embedding>"
                                         if self._active_prompt == "<random-embed>"
                                         else DEFAULT_PROMPT_TEMPLATE.format(task=self._active_prompt)),
                    "step": step,
                }, ensure_ascii=False, indent=2))
            except Exception as error:  # noqa: BLE001
                LOG.warning("Failed to write client_prompt.json: %s", error)
        proprio = _state_to_proprio(state_raw, self.state_norm, self.state_target_dim).to(
            self.device, dtype=torch.bfloat16
        )
        if verbose:
            LOG.info("state raw: %s", [round(v, 4) for v in vec])
            LOG.info("proprio z (raw+pad): %s", [round(float(x), 3) for x in proprio[0].float().cpu()])

        # 2) images: read raw cams, then build the robotwin 384x320 layout
        #    (top=cam0[256,320], bottom-left=cam1[128,160], bottom-right=black[128,160]).
        raw_cams: list[torch.Tensor] = []  # [3, H_raw, W_raw], range [0,1]
        for ck in self.cam_keys:
            if ck not in raw:
                raise KeyError(f"Camera key {ck!r} missing from observation; got keys={list(raw)}")
            img = np.asarray(raw[ck])
            if verbose:
                LOG.info("cam %r raw shape=%s dtype=%s mean=%.1f min=%d max=%d",
                         ck, img.shape, img.dtype,
                         float(img.mean()), int(img.min()), int(img.max()))
            if dump:
                _save_uint8_image(
                    img, self.dump_dir / f"step_{step:06d}_cam_{ck}_raw.png"
                )
            if img.ndim != 3 or img.shape[2] not in (3, 4):
                raise ValueError(f"unexpected image shape {img.shape}")
            if img.shape[2] == 4:
                img = img[..., :3]
            t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
            raw_cams.append(t)

        if len(raw_cams) not in (1, 2):
            raise ValueError(f"robotwin layout expects 1 or 2 cameras, got {len(raw_cams)}")

        # Match training: per-camera Resize to per_cam_hw ([240, 320]) BEFORE the
        # robotwin layout resizes ([256,320] / [128,160]).
        raw_cams = [TF.resize(t, list(self.per_cam_hw), antialias=True) for t in raw_cams]
        cam_top = TF.resize(raw_cams[0], [256, 320], antialias=True)            # [3,256,320]
        if len(raw_cams) >= 2:
            cam_left = TF.resize(raw_cams[1], [128, 160], antialias=True)
        else:
            cam_left = torch.zeros(3, 128, 160)
        cam_right = torch.zeros_like(cam_left)                                   # bottom-right black
        bottom = torch.cat([cam_left, cam_right], dim=-1)                        # [3,128,320]
        cropped = torch.cat([cam_top, bottom], dim=-2)                           # [3,384,320]

        # Normalize(0.5, 0.5) -> [-1, 1]
        img_final = (cropped - 0.5) / 0.5
        input_image = img_final.unsqueeze(0).to(self.device, dtype=torch.bfloat16)
        if verbose:
            t = img_final
            LOG.info("input_image shape=%s mean=%.3f min=%.3f max=%.3f (expected mean~0, range~[-1,1])",
                     tuple(input_image.shape), float(t.mean()), float(t.min()), float(t.max()))
        if dump:
            _save_unit_tensor(cropped, self.dump_dir / f"step_{step:06d}_concat.png")
            _save_normalized_tensor(
                img_final, self.dump_dir / f"step_{step:06d}_model_input.png"
            )

        # 3) FastWAM action diffusion (optionally joint video+action for dumping)
        t0 = time.perf_counter()
        want_video = (
            self.dump_video
            and self.dump_dir is not None
            and (self._get_actions_count % self.dump_video_every == 0)
        )
        infer_kwargs = dict(
            prompt=None,
            input_image=input_image,
            proprio=proprio,
            action_horizon=self.action_horizon,
            context=self.context,
            context_mask=self.context_mask,
            num_inference_steps=self.num_inference_steps,
        )
        if self.needs_num_video_frames:
            infer_kwargs["num_video_frames"] = self.num_video_frames

        video_frames = None
        if want_video and not self.dump_video_needs_separate_pass:
            # Joint model: a single infer_joint yields both action and video.
            out = self.model.infer_joint(test_action_with_infer_action=False, **infer_kwargs)
            video_frames = out.get("video", None)
        elif want_video and self.dump_video_needs_separate_pass:
            # Vanilla model: action from infer_action (correct mask); video from a
            # SEPARATE infer_joint pass used purely for visualization (not for control).
            out = self.model.infer_action(**infer_kwargs)
            try:
                video_out = self.model.infer_joint(
                    test_action_with_infer_action=False,
                    num_video_frames=self.num_video_frames_effective,
                    **infer_kwargs,
                )
                video_frames = video_out.get("video", None)
            except Exception as error:  # noqa: BLE001
                LOG.warning("Video-only infer_joint pass failed: %s", error)
        else:
            out = self.model.infer_action(**infer_kwargs)

        if video_frames:
            try:
                _save_video_frames(
                    video_frames,
                    self.dump_dir / f"step_{step:06d}_video",
                    fps=self.dump_video_fps,
                )
            except Exception as error:  # noqa: BLE001
                LOG.warning("Failed to save dumped video: %s", error)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # 4) inverse-normalize, slice n_motors, build TimedAction list
        a_norm = out["action"].detach().cpu()          # [H, action_target_dim]
        if a_norm.ndim != 2:
            raise ValueError(f"FastWAM action must be rank 2 [H,D], got {tuple(a_norm.shape)}")
        if a_norm.shape[0] < self.actions_per_chunk or a_norm.shape[1] < self.n_motors:
            raise ValueError(
                "FastWAM action shape is smaller than the requested joint chunk: "
                f"shape={tuple(a_norm.shape)} chunk={self.actions_per_chunk} motors={self.n_motors}"
            )
        if not torch.isfinite(a_norm).all():
            raise ValueError("FastWAM normalized action contains NaN or Inf")
        a_raw = _action_to_raw(a_norm, self.action_norm, self.n_motors)  # [H, n_motors]
        if not torch.isfinite(a_raw).all():
            raise ValueError("FastWAM raw action contains NaN or Inf")

        # Inverse action_state_transforms (e.g. RelativeJointTransform.backward:
        # action_delta + state[:1] -> absolute action). Matches training postprocess
        # order: merger.backward -> normalizer.backward -> transform.backward.
        if self.action_state_transforms is not None:
            batch = {
                "action": {"default": a_raw.unsqueeze(0)},          # [1, H, n_motors]
                "state": {"default": state_raw.unsqueeze(0).unsqueeze(0)},  # [1, 1, n_motors]
            }
            for trans in reversed(self.action_state_transforms):
                batch = trans.backward(batch)
            a_raw = batch["action"]["default"][0]                   # [H, n_motors]
            if not torch.isfinite(a_raw).all():
                raise ValueError("FastWAM action contains NaN/Inf after transform backward")

        if verbose:
            LOG.info("action z-score [step0]: %s", [round(float(x), 3) for x in a_norm[0].float()])
            for i in (0, 1, self.action_horizon // 2, self.action_horizon - 1):
                LOG.info("action raw  [step%2d]: %s", i,
                         [round(float(x), 4) for x in a_raw[i]])
            LOG.info("delta(action[0] - state): %s",
                     [round(float(a_raw[0, j] - state_raw[j]), 4) for j in range(self.n_motors)])

        K = min(self.actions_per_chunk, a_raw.shape[0])
        dt = 1.0 / float(self.fps)
        server_send_timestamp = time.time()
        chunk = [
            TimedAction(
                timestamp=ts + i * dt,
                timestep=step + i,
                action=a_raw[i].clone(),
                server_send_timestamp=server_send_timestamp,
            )
            for i in range(K)
        ]
        # ---- always-on diagnostic logging (cheap, helps debug repetitive motion) ----
        if self._last_predicted_obs_step is not None and step == self._last_predicted_obs_step:
            self._stale_obs_count += 1
        else:
            self._stale_obs_count = 0
        self._last_predicted_obs_step = step

        # chunk variance: L2 between action[0] and action[K-1] in raw units
        a0 = a_raw[0].float()
        aK = a_raw[K - 1].float()
        chunk_l2 = float(torch.linalg.norm(aK - a0))
        chunk_max_abs_delta = float((aK - a0).abs().max())
        # |action[0] - state| -- if near 0, model just echoes current state -> stays still
        target_vs_state = float(torch.linalg.norm(a0 - state_raw))

        wall_age_ms = (time.time() - ts) * 1000.0
        LOG.info(
            "step=%d ts_age=%.0fms chunk_len=%d infer=%.0fms "
            "chunk_l2(0->K)=%.3f max_delta=%.3f |a[0]-state|=%.3f stale_obs_streak=%d",
            step, wall_age_ms, K, infer_ms,
            chunk_l2, chunk_max_abs_delta, target_vs_state, self._stale_obs_count,
        )
        if self._stale_obs_count >= 3:
            LOG.warning(
                "Same obs.step=%d used for %d consecutive predictions! "
                "Client may not be streaming observations.",
                step, self._stale_obs_count + 1,
            )
        return chunk


# ---- entrypoint ---------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-config", required=True,
                    help="Path to runs/frank3_finetune/<RUN>/config.yaml saved by trainer")
    ap.add_argument("--checkpoint", required=True,
                    help="Full weights .pt (runs/.../checkpoints/weights/step_NNNNNN.pt) "
                         "or LoRA adapter dir (runs/.../checkpoints/adapters/step_NNNNNN/)")
    ap.add_argument("--stats", required=True, help="runs/.../dataset_stats.json")
    ap.add_argument("--text-cache", required=True,
                    help="text_embedding_cache_dir from training (e.g. data/text_embeds_cache/frank3)")
    ap.add_argument("--prompt", required=True, nargs="+",
                    help="One or more task instructions (raw `task` strings from your dataset's "
                         "meta/tasks.jsonl). The server pre-loads embeddings for all of them and "
                         "switches at inference time based on the client's per-observation `task` field.")

    ap.add_argument("--port", type=int, default=15173)
    ap.add_argument("--device", default="cuda:0")

    ap.add_argument("--action-horizon", type=int, default=32)
    ap.add_argument("--actions-per-chunk", type=int, default=16)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--num-inference-steps", type=int, default=10)

    ap.add_argument("--per-cam-hw", type=int, nargs=2, default=[240, 320],
                    help="Per-camera HxW used as the first resize step (matches training "
                         "shape_meta). Defaults to [240, 320].")
    ap.add_argument("--cam-keys", nargs="+", default=["camera1", "camera2"],
                    help="Raw camera keys in the Franka robot observation; order MUST match training "
                         "(camera1=front->top first, then camera2=wrist.left->bottom-left)")
    ap.add_argument("--motor-keys", nargs="+",
                    default=["fr3_joint1.pos", "fr3_joint2.pos", "fr3_joint3.pos",
                             "fr3_joint4.pos", "fr3_joint5.pos", "fr3_joint6.pos",
                             "fr3_joint7.pos", "gripper.pos"],
                    help="Ordered joint-space state keys (7 FR3 joints + gripper); order MUST match "
                         "the convert_frank3_to_lerobot state concatenation (qpos7 + gripper1)")

    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--diagnose-n", type=int, default=3,
                    help="Print verbose diagnostic logs (obs keys, image stats, raw actions) for the "
                         "first N GetActions calls. Set to 0 to disable.")
    ap.add_argument("--dump-images-dir", default=None,
                    help="If set, on EVERY inference call save raw per-cam, post-concat and "
                         "final model input PNGs under this directory. Files are grouped under "
                         "<dir>/run_<startup_ts>/session_NNN/ (rotated per client session).")
    ap.add_argument("--dump-video", action="store_true",
                    help="If set, generate and save the model's video as an mp4/gif under the "
                         "dump dir. Works for joint models (video comes from the same infer_joint "
                         "call) and vanilla models (a SEPARATE infer_joint pass, not used for "
                         "control). Requires --dump-images-dir. NOTE: runs full video diffusion + "
                         "VAE decode, MUCH slower — debug only.")
    ap.add_argument("--dump-video-every", type=int, default=1,
                    help="Only save/generate video every N GetActions calls (default 1 = every call). "
                         "Higher values reduce the latency impact of --dump-video.")
    ap.add_argument("--dump-video-fps", type=int, default=None,
                    help="FPS for the saved video (default: server --fps).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    servicer = FastWAMServicer(args)
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=2),
        options=[
            ("grpc.max_send_message_length", 100 * 1024 * 1024),
            ("grpc.max_receive_message_length", 100 * 1024 * 1024),
        ],
    )
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(servicer, server)
    server.add_insecure_port(f"[::]:{args.port}")
    server.start()
    LOG.info("Franka FastWAM async server listening on :%d", args.port)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        LOG.info("Shutting down...")
        servicer.shutdown_event.set()
        server.stop(grace=1.0)


if __name__ == "__main__":
    main()
