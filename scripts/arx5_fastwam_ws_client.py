#!/usr/bin/env python
from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import ssl
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fastwam.deployment.ws_protocol import (
    CAMERA_NAMES,
    EEF_NAMES,
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    ProtocolError,
    decode_json_message,
    encode_json_message,
    make_hello,
    pack_observation,
    validate_actions,
)


LOG = logging.getLogger("arx5_fastwam_ws_client")


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (np.asarray(angle, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def clip_x5_action(
    current_state: list[float] | np.ndarray,
    desired_action: list[float] | np.ndarray,
    *,
    max_xyz_step_m: float,
    max_rpy_step_rad: float,
    max_gripper_step: float,
    gripper_min: float,
    gripper_max: float,
) -> np.ndarray:
    current = np.asarray(current_state, dtype=float)
    desired = np.asarray(desired_action, dtype=float)
    if current.shape != (7,) or desired.shape != (7,):
        raise ValueError("current_state and desired_action must each have shape (7,)")
    if not np.isfinite(current).all() or not np.isfinite(desired).all():
        raise ValueError("current state or desired action contains NaN/Inf")
    safe = current.copy()
    safe[:3] += np.clip(desired[:3] - current[:3], -max_xyz_step_m, max_xyz_step_m)
    safe[3:6] = wrap_angle(
        current[3:6]
        + np.clip(
            wrap_angle(desired[3:6] - current[3:6]),
            -max_rpy_step_rad,
            max_rpy_step_rad,
        )
    )
    safe[6] = np.clip(
        current[6] + np.clip(desired[6] - current[6], -max_gripper_step, max_gripper_step),
        gripper_min,
        gripper_max,
    )
    return safe


class OpenCVCameras:
    def __init__(
        self,
        paths: dict[str, str],
        *,
        width: int,
        height: int,
        fps: int,
        jpeg_quality: int,
    ):
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError(
                "OpenCV is required on the client: pip install -e '.[deployment-client]'"
            ) from error
        self.cv2 = cv2
        self.jpeg_quality = jpeg_quality
        self.captures: dict[str, Any] = {}
        try:
            for name in CAMERA_NAMES:
                capture = cv2.VideoCapture(paths[name], cv2.CAP_V4L2)
                if not capture.isOpened():
                    raise RuntimeError(f"failed to open camera {name!r} at {paths[name]!r}")
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                capture.set(cv2.CAP_PROP_FPS, fps)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.captures[name] = capture
            for _ in range(3):
                self.read_jpegs()
        except BaseException:
            self.close()
            raise

    def read_jpegs(self) -> dict[str, bytes]:
        result: dict[str, bytes] = {}
        for name in CAMERA_NAMES:
            ok, frame = self.captures[name].read()
            if not ok or frame is None:
                raise RuntimeError(f"failed to read camera {name!r}")
            ok, encoded = self.cv2.imencode(
                ".jpg",
                frame,
                [self.cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
            )
            if not ok:
                raise RuntimeError(f"failed to encode camera {name!r} as JPEG")
            result[name] = encoded.tobytes()
        return result

    def close(self) -> None:
        for capture in self.captures.values():
            capture.release()
        self.captures.clear()


class X5Hardware:
    def __init__(self, args: argparse.Namespace):
        sdk_root = Path(args.arx_sdk_root).expanduser().resolve()
        if not sdk_root.is_dir():
            raise FileNotFoundError(f"ARX SDK root not found: {sdk_root}")
        if str(sdk_root) not in sys.path:
            sys.path.insert(0, str(sdk_root))
        try:
            from bimanual import SingleArm
        except ImportError as error:
            raise RuntimeError(f"cannot import bimanual.SingleArm from {sdk_root}") from error

        self.args = args
        self.arm: Any | None = None
        self.cameras: OpenCVCameras | None = None
        try:
            self.arm = SingleArm({"can_port": args.can_interface, "type": args.arm_type})
            self.cameras = OpenCVCameras(
                {
                    "wrist": args.wrist_camera,
                    "left": args.left_camera,
                    "right": args.right_camera,
                },
                width=args.width,
                height=args.height,
                fps=args.fps,
                jpeg_quality=args.jpeg_quality,
            )
        except BaseException:
            self.close()
            raise

    def read_state(self) -> list[float]:
        if self.arm is None:
            raise RuntimeError("X5 arm is closed")
        pose = np.asarray(self.arm.get_ee_pose_xyzrpy(), dtype=float)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise RuntimeError(f"X5 SDK returned an invalid EEF pose: {pose}")
        gripper = float(self.arm.get_gripper_pos())
        state = [*pose.tolist(), gripper]
        if not all(math.isfinite(value) for value in state):
            raise RuntimeError("X5 SDK returned a non-finite gripper value")
        return state

    def capture_observation(self) -> tuple[list[float], dict[str, bytes]]:
        state = self.read_state()
        if self.cameras is None:
            raise RuntimeError("cameras are closed")
        return state, self.cameras.read_jpegs()

    def execute(self, desired: list[float]) -> list[float]:
        if self.arm is None:
            raise RuntimeError("X5 arm is closed")
        current = self.read_state()
        safe = clip_x5_action(
            current,
            desired,
            max_xyz_step_m=self.args.max_xyz_step_m,
            max_rpy_step_rad=self.args.max_rpy_step_rad,
            max_gripper_step=self.args.max_gripper_step,
            gripper_min=self.args.gripper_min,
            gripper_max=self.args.gripper_max,
        )
        self.arm.set_ee_pose_xyzrpy(safe[:6], duration=0)
        self.arm.set_gripper_pos(float(safe[6]))
        if self.arm.fault is not None:
            raise RuntimeError(f"X5 safety fault: {self.arm.fault}")
        return safe.tolist()

    def close(self) -> None:
        if self.cameras is not None:
            self.cameras.close()
            self.cameras = None
        arm = self.arm
        self.arm = None
        if arm is None:
            return
        try:
            if self.args.shutdown_mode == "home-damp":
                LOG.warning("returning X5 home before shutdown")
                accepted = arm.go_home(duration=self.args.home_duration, wait=True)
                if accepted is False:
                    LOG.error("X5 SDK rejected the home command")
            if self.args.shutdown_mode in ("damp", "home-damp"):
                LOG.warning("entering X5 damping protection")
                accepted = arm.damp(self.args.damping_seconds)
                if accepted is False:
                    raise RuntimeError("X5 SDK rejected the damping command")
        except BaseException:
            LOG.exception("normal X5 shutdown failed; trying protection mode")
            try:
                arm.protect_mode()
            except BaseException:
                LOG.exception("X5 protection mode failed; cut arm power immediately")
        finally:
            try:
                arm.close()
            except BaseException:
                LOG.exception("failed to close X5 SDK")


@dataclass
class QueuedAction:
    timestep: int
    values: list[float]


class ARX5WebSocketClient:
    def __init__(self, hardware: X5Hardware, args: argparse.Namespace):
        self.hardware = hardware
        self.args = args
        self.actions: deque[QueuedAction] = deque()
        self.next_timestep = 0
        self.next_request_id = 0
        self.pending_request_id: int | None = None
        self.pending_since: float | None = None
        self.receiver_error: BaseException | None = None
        self.running = True

    async def _handshake(self, websocket: Any) -> None:
        hello = make_hello(
            fps=self.args.fps,
            actions_per_chunk=self.args.actions_per_chunk,
            task=self.args.task,
            token=self.args.token,
            dry_run=self.args.dry_run,
        )
        await websocket.send(encode_json_message(hello))
        raw = await asyncio.wait_for(websocket.recv(), timeout=self.args.connect_timeout)
        ack = decode_json_message(raw, expected_type="hello_ack")
        if int(ack.get("fps", -1)) != self.args.fps:
            raise ProtocolError("server acknowledged a different fps")
        if int(ack.get("actions_per_chunk", -1)) != self.args.actions_per_chunk:
            raise ProtocolError("server acknowledged a different actions_per_chunk")
        LOG.info(
            "connected to policy server (protocol=%d, dry_run=%s)",
            PROTOCOL_VERSION,
            self.args.dry_run,
        )

    async def _send_observation(self, websocket: Any) -> None:
        state, images = await asyncio.to_thread(self.hardware.capture_observation)
        request_id = self.next_request_id
        self.next_request_id += 1
        message = pack_observation(
            request_id=request_id,
            timestep=self.next_timestep,
            timestamp=time.time(),
            state=state,
            images=images,
            task=self.args.task,
        )
        await websocket.send(message)
        self.pending_request_id = request_id
        self.pending_since = time.monotonic()
        LOG.debug(
            "sent observation req=%d step=%d bytes=%d queue=%d",
            request_id,
            self.next_timestep,
            len(message),
            len(self.actions),
        )

    def _merge_actions(
        self,
        *,
        observation_timestep: int,
        action_values: list[list[float]],
    ) -> None:
        future = {
            action.timestep: action
            for action in self.actions
            if action.timestep >= self.next_timestep
        }
        for index, values in enumerate(action_values):
            timestep = observation_timestep + index
            if timestep >= self.next_timestep:
                future[timestep] = QueuedAction(timestep=timestep, values=values)
        self.actions = deque(future[timestep] for timestep in sorted(future))

    async def _receive(self, websocket: Any) -> None:
        try:
            async for raw in websocket:
                payload = decode_json_message(raw)
                message_type = payload.get("type")
                if message_type == "pong":
                    continue
                if message_type != "actions":
                    raise ProtocolError(f"unexpected server message type: {message_type!r}")
                action_values = validate_actions(payload)
                request_id = int(payload.get("request_id", -1))
                if request_id != self.pending_request_id:
                    raise ProtocolError(
                        f"action request_id mismatch: pending={self.pending_request_id}, got={request_id}"
                    )
                observation_timestep = int(payload.get("observation_timestep", -1))
                self._merge_actions(
                    observation_timestep=observation_timestep,
                    action_values=action_values,
                )
                round_trip_ms = (
                    (time.monotonic() - self.pending_since) * 1000.0
                    if self.pending_since is not None
                    else float("nan")
                )
                self.pending_request_id = None
                self.pending_since = None
                LOG.info(
                    "received req=%d obs_step=%d actions=%d future=%d infer=%.0fms rtt=%.0fms",
                    request_id,
                    observation_timestep,
                    len(action_values),
                    len(self.actions),
                    float(payload.get("inference_ms", 0.0)),
                    round_trip_ms,
                )
            self.running = False
        except BaseException as error:
            self.receiver_error = error
            self.running = False

    async def _control_loop(self, websocket: Any) -> None:
        period = 1.0 / self.args.fps
        session_start = time.monotonic()
        while self.running:
            tick_start = time.monotonic()
            if self.receiver_error is not None:
                raise self.receiver_error
            if self.args.max_session_seconds > 0 and (
                tick_start - session_start >= self.args.max_session_seconds
            ):
                LOG.info("maximum session duration reached")
                return
            if self.pending_since is not None and (
                tick_start - self.pending_since > self.args.server_timeout
            ):
                self.actions.clear()
                raise TimeoutError(
                    f"policy server did not answer request {self.pending_request_id} "
                    f"within {self.args.server_timeout:.1f}s"
                )

            while self.actions and self.actions[0].timestep < self.next_timestep:
                self.actions.popleft()
            if self.actions and self.actions[0].timestep == self.next_timestep:
                queued = self.actions.popleft()
                if self.args.dry_run:
                    LOG.info("dry-run action step=%d values=%s", queued.timestep, queued.values)
                else:
                    await asyncio.to_thread(self.hardware.execute, queued.values)
                self.next_timestep += 1

            threshold = self.args.actions_per_chunk * self.args.chunk_size_threshold
            if self.pending_request_id is None and len(self.actions) <= threshold:
                await self._send_observation(websocket)

            elapsed = time.monotonic() - tick_start
            await asyncio.sleep(max(0.0, period - elapsed))

    async def run_connection(self, websocket: Any) -> None:
        await self._handshake(websocket)
        receiver = asyncio.create_task(self._receive(websocket))
        try:
            await self._control_loop(websocket)
        finally:
            self.running = False
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ARX5 against a remote FastWAM WebSocket server.")
    parser.add_argument("--server-url", required=True, help="ws://host:8765 or wss://host:8765")
    parser.add_argument("--task", required=True)
    parser.add_argument(
        "--arx-sdk-root",
        default=os.environ.get("ARX5_SDK_ROOT", "/data/genghaotian/ARX5_beta"),
    )
    parser.add_argument("--can-interface", default="can1")
    parser.add_argument("--arm-type", type=int, default=2)
    parser.add_argument("--wrist-camera", default="/dev/video10")
    parser.add_argument("--left-camera", default="/dev/video4")
    parser.add_argument("--right-camera", default="/dev/video16")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--actions-per-chunk", type=int, default=16)
    parser.add_argument("--chunk-size-threshold", type=float, default=0.5)
    parser.add_argument("--server-timeout", type=float, default=30.0)
    parser.add_argument("--connect-timeout", type=float, default=10.0)
    parser.add_argument("--max-session-seconds", type=float, default=0.0)
    parser.add_argument("--token", default=os.environ.get("FASTWAM_WS_TOKEN"))
    parser.add_argument("--tls-ca")
    parser.add_argument("--insecure-skip-tls-verify", action="store_true")
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="receive and log actions without moving the robot; use --no-dry-run to enable motion",
    )
    parser.add_argument("--max-xyz-step-m", type=float, default=0.01)
    parser.add_argument("--max-rpy-step-rad", type=float, default=0.05)
    parser.add_argument("--max-gripper-step", type=float, default=0.08)
    parser.add_argument("--gripper-min", type=float, default=-3.4)
    parser.add_argument("--gripper-max", type=float, default=0.1)
    parser.add_argument(
        "--shutdown-mode",
        choices=("damp", "home-damp", "close"),
        default="damp",
    )
    parser.add_argument("--home-duration", type=float, default=0.5)
    parser.add_argument("--damping-seconds", type=float, default=2.0)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    positive = (
        args.width,
        args.height,
        args.fps,
        args.actions_per_chunk,
        args.server_timeout,
        args.connect_timeout,
        args.max_xyz_step_m,
        args.max_rpy_step_rad,
        args.max_gripper_step,
    )
    if not all(math.isfinite(value) and value > 0 for value in positive):
        parser.error("dimensions, rates, timeouts, and safety step limits must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("jpeg-quality must be in [1, 100]")
    if not 0 <= args.chunk_size_threshold < 1:
        parser.error("chunk-size-threshold must be in [0, 1)")
    if args.gripper_min >= args.gripper_max:
        parser.error("gripper-min must be smaller than gripper-max")
    if args.max_session_seconds < 0 or args.home_duration < 0 or args.damping_seconds < 0:
        parser.error("session and shutdown durations must be non-negative")
    if args.insecure_skip_tls_verify and not args.server_url.startswith("wss://"):
        parser.error("--insecure-skip-tls-verify is only valid with wss://")
    return args


def make_ssl_context(args: argparse.Namespace) -> ssl.SSLContext | bool | None:
    if not args.server_url.startswith("wss://"):
        return None
    context = ssl.create_default_context(cafile=args.tls_ca)
    if args.insecure_skip_tls_verify:
        LOG.warning("TLS certificate verification is disabled")
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    return context


async def run_client(args: argparse.Namespace, hardware: X5Hardware) -> None:
    try:
        from websockets.asyncio.client import connect
    except ImportError as error:
        raise RuntimeError("install deployment dependencies: pip install -e '.[deployment-client]'") from error

    ssl_context = make_ssl_context(args)
    async with connect(
        args.server_url,
        ssl=ssl_context,
        proxy=None,
        open_timeout=args.connect_timeout,
        max_size=MAX_MESSAGE_BYTES,
        compression=None,
        ping_interval=20,
        ping_timeout=20,
        close_timeout=5,
    ) as websocket:
        await ARX5WebSocketClient(hardware, args).run_connection(websocket)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    if args.dry_run:
        LOG.warning("DRY-RUN is enabled: the robot will not execute model actions")
    else:
        LOG.warning("LIVE CONTROL enabled: keep the emergency power cut-off within reach")

    hardware = X5Hardware(args)
    try:
        asyncio.run(run_client(args, hardware))
    except KeyboardInterrupt:
        LOG.info("client interrupted")
    finally:
        hardware.close()


if __name__ == "__main__":
    main()
