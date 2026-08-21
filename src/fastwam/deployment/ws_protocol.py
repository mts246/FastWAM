from __future__ import annotations

import json
import hmac
import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any


PROTOCOL_VERSION = 1
CAMERA_NAMES = ("wrist", "left", "right")
EEF_NAMES = ("eef.x", "eef.y", "eef.z", "eef.roll", "eef.pitch", "eef.yaw", "eef.gripper")

_MAGIC = b"FWX5"
_PREFIX = struct.Struct("!4sI")
MAX_HEADER_BYTES = 64 * 1024
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_MESSAGE_BYTES = 32 * 1024 * 1024


class ProtocolError(ValueError):
    pass


def _finite_floats(values: Sequence[float], *, name: str, expected: int) -> list[float]:
    if len(values) != expected:
        raise ProtocolError(f"{name} must contain {expected} values, got {len(values)}")
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ProtocolError(f"{name} contains NaN or Inf")
    return result


def encode_json_message(message: Mapping[str, Any]) -> str:
    payload = dict(message)
    payload.setdefault("protocol_version", PROTOCOL_VERSION)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def decode_json_message(message: str | bytes, *, expected_type: str | None = None) -> dict[str, Any]:
    if isinstance(message, bytes):
        try:
            message = message.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ProtocolError("expected a UTF-8 JSON message") from error
    try:
        payload = json.loads(message)
    except (TypeError, json.JSONDecodeError) as error:
        raise ProtocolError("invalid JSON message") from error
    if not isinstance(payload, dict):
        raise ProtocolError("JSON message must be an object")
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolError(
            f"protocol version mismatch: expected {PROTOCOL_VERSION}, "
            f"got {payload.get('protocol_version')!r}"
        )
    if expected_type is not None and payload.get("type") != expected_type:
        raise ProtocolError(f"expected message type {expected_type!r}, got {payload.get('type')!r}")
    return payload


def make_hello(
    *,
    fps: int,
    actions_per_chunk: int,
    task: str,
    token: str | None,
    dry_run: bool,
) -> dict[str, Any]:
    if fps <= 0 or actions_per_chunk <= 0:
        raise ProtocolError("fps and actions_per_chunk must be positive")
    return {
        "type": "hello",
        "protocol_version": PROTOCOL_VERSION,
        "fps": int(fps),
        "actions_per_chunk": int(actions_per_chunk),
        "camera_names": list(CAMERA_NAMES),
        "eef_names": list(EEF_NAMES),
        "task": str(task),
        "token": token,
        "dry_run": bool(dry_run),
    }


def validate_hello(
    payload: Mapping[str, Any],
    *,
    fps: int,
    actions_per_chunk: int,
    token: str | None,
) -> None:
    if payload.get("type") != "hello" or payload.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolError("invalid hello message or protocol version")
    if int(payload.get("fps", -1)) != fps:
        raise ProtocolError(f"fps mismatch: server={fps}, client={payload.get('fps')!r}")
    if int(payload.get("actions_per_chunk", -1)) != actions_per_chunk:
        raise ProtocolError(
            "actions_per_chunk mismatch: "
            f"server={actions_per_chunk}, client={payload.get('actions_per_chunk')!r}"
        )
    if tuple(payload.get("camera_names", ())) != CAMERA_NAMES:
        raise ProtocolError(f"camera order must be {CAMERA_NAMES}")
    if tuple(payload.get("eef_names", ())) != EEF_NAMES:
        raise ProtocolError(f"EEF order must be {EEF_NAMES}")
    if token is not None:
        client_token = payload.get("token")
        if not isinstance(client_token, str) or not hmac.compare_digest(client_token, token):
            raise ProtocolError("authentication failed")
    if not isinstance(payload.get("task"), str) or not payload["task"].strip():
        raise ProtocolError("task must be a non-empty string")


def pack_observation(
    *,
    request_id: int,
    timestep: int,
    timestamp: float,
    state: Sequence[float],
    images: Mapping[str, bytes],
    task: str,
) -> bytes:
    if request_id < 0 or timestep < 0:
        raise ProtocolError("request_id and timestep must be non-negative")
    if not math.isfinite(timestamp):
        raise ProtocolError("timestamp must be finite")
    if tuple(images) != CAMERA_NAMES:
        raise ProtocolError(f"images must be ordered exactly as {CAMERA_NAMES}, got {tuple(images)}")

    image_descriptors: list[dict[str, Any]] = []
    image_payloads: list[bytes] = []
    for name in CAMERA_NAMES:
        image = images[name]
        if not isinstance(image, bytes) or not image:
            raise ProtocolError(f"camera {name!r} must contain non-empty JPEG bytes")
        if len(image) > MAX_IMAGE_BYTES:
            raise ProtocolError(f"camera {name!r} JPEG exceeds {MAX_IMAGE_BYTES} bytes")
        image_descriptors.append({"name": name, "length": len(image), "encoding": "jpeg"})
        image_payloads.append(image)

    header = {
        "type": "observation",
        "protocol_version": PROTOCOL_VERSION,
        "request_id": int(request_id),
        "timestep": int(timestep),
        "timestamp": float(timestamp),
        "state": _finite_floats(state, name="state", expected=len(EEF_NAMES)),
        "task": str(task),
        "images": image_descriptors,
    }
    header_bytes = encode_json_message(header).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ProtocolError("observation header is too large")
    message = _PREFIX.pack(_MAGIC, len(header_bytes)) + header_bytes + b"".join(image_payloads)
    if len(message) > MAX_MESSAGE_BYTES:
        raise ProtocolError(f"observation exceeds {MAX_MESSAGE_BYTES} bytes")
    return message


def unpack_observation(message: bytes) -> tuple[dict[str, Any], dict[str, bytes]]:
    if not isinstance(message, bytes):
        raise ProtocolError("observation must be a binary WebSocket message")
    if len(message) < _PREFIX.size or len(message) > MAX_MESSAGE_BYTES:
        raise ProtocolError("invalid observation message size")
    magic, header_length = _PREFIX.unpack_from(message)
    if magic != _MAGIC:
        raise ProtocolError("invalid observation magic")
    if header_length <= 0 or header_length > MAX_HEADER_BYTES:
        raise ProtocolError("invalid observation header length")
    payload_offset = _PREFIX.size + header_length
    if payload_offset > len(message):
        raise ProtocolError("truncated observation header")
    header = decode_json_message(
        message[_PREFIX.size:payload_offset],
        expected_type="observation",
    )

    try:
        request_id = int(header["request_id"])
        timestep = int(header["timestep"])
        timestamp = float(header["timestamp"])
        state = header["state"]
        descriptors = header["images"]
    except (KeyError, TypeError, ValueError) as error:
        raise ProtocolError("observation header is missing required fields") from error
    if request_id < 0 or timestep < 0 or not math.isfinite(timestamp):
        raise ProtocolError("invalid request_id, timestep, or timestamp")
    header["state"] = _finite_floats(state, name="state", expected=len(EEF_NAMES))
    if not isinstance(header.get("task"), str):
        raise ProtocolError("observation task must be a string")
    if not isinstance(descriptors, list) or len(descriptors) != len(CAMERA_NAMES):
        raise ProtocolError("observation must contain exactly three camera descriptors")

    images: dict[str, bytes] = {}
    offset = payload_offset
    for expected_name, descriptor in zip(CAMERA_NAMES, descriptors, strict=True):
        if not isinstance(descriptor, dict):
            raise ProtocolError("invalid camera descriptor")
        name = descriptor.get("name")
        if name != expected_name or descriptor.get("encoding") != "jpeg":
            raise ProtocolError(f"expected JPEG camera {expected_name!r}, got {descriptor!r}")
        try:
            length = int(descriptor["length"])
        except (KeyError, TypeError, ValueError) as error:
            raise ProtocolError(f"invalid length for camera {name!r}") from error
        if length <= 0 or length > MAX_IMAGE_BYTES or offset + length > len(message):
            raise ProtocolError(f"invalid or truncated JPEG for camera {name!r}")
        images[name] = message[offset : offset + length]
        offset += length
    if offset != len(message):
        raise ProtocolError("observation contains trailing bytes")
    return header, images


def make_actions(
    *,
    request_id: int,
    observation_timestep: int,
    actions: Sequence[Sequence[float]],
    inference_ms: float,
    server_timestamp: float,
) -> dict[str, Any]:
    if request_id < 0 or observation_timestep < 0:
        raise ProtocolError("request_id and observation_timestep must be non-negative")
    action_values = [
        _finite_floats(action, name=f"actions[{index}]", expected=len(EEF_NAMES))
        for index, action in enumerate(actions)
    ]
    if not action_values:
        raise ProtocolError("actions must not be empty")
    if not math.isfinite(inference_ms) or not math.isfinite(server_timestamp):
        raise ProtocolError("inference_ms and server_timestamp must be finite")
    return {
        "type": "actions",
        "protocol_version": PROTOCOL_VERSION,
        "request_id": int(request_id),
        "observation_timestep": int(observation_timestep),
        "actions": action_values,
        "inference_ms": float(inference_ms),
        "server_timestamp": float(server_timestamp),
    }


def validate_actions(payload: Mapping[str, Any]) -> list[list[float]]:
    if payload.get("type") != "actions" or payload.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolError("invalid actions message or protocol version")
    actions = payload.get("actions")
    if not isinstance(actions, list) or not actions:
        raise ProtocolError("actions must be a non-empty list")
    return [
        _finite_floats(action, name=f"actions[{index}]", expected=len(EEF_NAMES))
        for index, action in enumerate(actions)
    ]
