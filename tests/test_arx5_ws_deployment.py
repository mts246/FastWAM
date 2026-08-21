from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from fastwam.datasets.lerobot.transforms.rotation import PoseRotationTransform
from fastwam.deployment.ws_protocol import (
    CAMERA_NAMES,
    ProtocolError,
    decode_json_message,
    encode_json_message,
    make_actions,
    make_hello,
    pack_observation,
    unpack_observation,
    validate_actions,
    validate_hello,
)
from scripts.arx5_fastwam_ws_client import clip_x5_action
from scripts.arx5_fastwam_ws_server import WebSocketPolicyServer, build_robotwin_input


def test_observation_binary_protocol_round_trip() -> None:
    images = {name: f"jpeg-{name}".encode() for name in CAMERA_NAMES}
    message = pack_observation(
        request_id=4,
        timestep=12,
        timestamp=123.5,
        state=[0.1, 0.2, 0.3, -0.4, 0.5, -0.6, -1.2],
        images=images,
        task="Put the block into the bowl.",
    )
    header, decoded_images = unpack_observation(message)
    assert header["request_id"] == 4
    assert header["timestep"] == 12
    assert header["state"][6] == pytest.approx(-1.2)
    assert decoded_images == images

    with pytest.raises(ProtocolError, match="trailing bytes"):
        unpack_observation(message + b"x")


def test_handshake_and_actions_validation() -> None:
    hello = make_hello(
        fps=30,
        actions_per_chunk=16,
        task="task",
        token="secret",
        dry_run=True,
    )
    validate_hello(hello, fps=30, actions_per_chunk=16, token="secret")
    with pytest.raises(ProtocolError, match="authentication"):
        validate_hello(hello, fps=30, actions_per_chunk=16, token="wrong")

    actions = make_actions(
        request_id=2,
        observation_timestep=8,
        actions=[[0.0] * 7, [1.0] * 7],
        inference_ms=10.0,
        server_timestamp=100.0,
    )
    decoded = decode_json_message(encode_json_message(actions), expected_type="actions")
    assert validate_actions(decoded) == [[0.0] * 7, [1.0] * 7]


def test_robotwin_three_camera_layout() -> None:
    red = np.zeros((24, 32, 3), dtype=np.uint8)
    red[..., 0] = 255
    green = np.zeros_like(red)
    green[..., 1] = 255
    blue = np.zeros_like(red)
    blue[..., 2] = 255
    output = build_robotwin_input(
        {"wrist": red, "left": green, "right": blue},
        per_cam_hw=(24, 32),
    )
    assert output.shape == (3, 384, 320)
    assert output[:, 100, 100].tolist() == pytest.approx([1.0, -1.0, -1.0])
    assert output[:, 320, 60].tolist() == pytest.approx([-1.0, 1.0, -1.0])
    assert output[:, 320, 260].tolist() == pytest.approx([-1.0, -1.0, 1.0])


def test_eef_rotation_transform_round_trip() -> None:
    transform = PoseRotationTransform(
        rotation_type="euler_xyz_to_rotation_6d",
        category_keys={"state": ["default"]},
    )
    pose = torch.tensor(
        [[0.4, -0.2, 0.5, 0.3, -0.4, 1.2, -1.0]],
        dtype=torch.float32,
    )
    forward = transform.forward({"state": {"default": pose.clone()}})
    assert forward["state"]["default"].shape == (1, 10)
    backward = transform.backward(forward)
    assert backward["state"]["default"] == pytest.approx(pose, abs=1e-5)


def test_x5_action_safety_clipping() -> None:
    current = np.array([0.4, 0.0, 0.3, 3.13, 0.0, 0.0, -1.0])
    desired = np.array([1.0, -1.0, 0.0, -3.13, 1.0, -1.0, 1.0])
    safe = clip_x5_action(
        current,
        desired,
        max_xyz_step_m=0.01,
        max_rpy_step_rad=0.05,
        max_gripper_step=0.08,
        gripper_min=-3.4,
        gripper_max=0.1,
    )
    assert safe[:3] == pytest.approx([0.41, -0.01, 0.29])
    assert abs(float(((safe[3] - current[3] + np.pi) % (2 * np.pi)) - np.pi)) <= 0.05
    assert safe[4:6] == pytest.approx([0.05, -0.05])
    assert safe[6] == pytest.approx(-0.92)

    with pytest.raises(ValueError, match="NaN"):
        clip_x5_action(
            current,
            [float("nan")] * 7,
            max_xyz_step_m=0.01,
            max_rpy_step_rad=0.05,
            max_gripper_step=0.08,
            gripper_min=-3.4,
            gripper_max=0.1,
        )


def test_websocket_server_round_trip() -> None:
    class FakePolicy:
        prompt_contexts = {"task": (None, None)}

        @staticmethod
        def predict(state, images, task):
            assert state == [0.0] * 7
            assert tuple(images) == CAMERA_NAMES
            assert task == "task"
            return [[0.25] * 7, [0.5] * 7], 3.0

    async def scenario() -> None:
        args = SimpleNamespace(
            handshake_timeout=2.0,
            fps=30,
            actions_per_chunk=2,
            token="secret",
        )
        policy_server = WebSocketPolicyServer(FakePolicy(), args)
        async with serve(policy_server.handler, "127.0.0.1", 0, compression=None) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(
                f"ws://127.0.0.1:{port}",
                compression=None,
                proxy=None,
            ) as websocket:
                await websocket.send(
                    encode_json_message(
                        make_hello(
                            fps=30,
                            actions_per_chunk=2,
                            task="task",
                            token="secret",
                            dry_run=True,
                        )
                    )
                )
                decode_json_message(await websocket.recv(), expected_type="hello_ack")
                await websocket.send(
                    pack_observation(
                        request_id=0,
                        timestep=0,
                        timestamp=1.0,
                        state=[0.0] * 7,
                        images={name: b"jpeg" for name in CAMERA_NAMES},
                        task="task",
                    )
                )
                response = decode_json_message(await websocket.recv(), expected_type="actions")
                assert validate_actions(response) == [[0.25] * 7, [0.5] * 7]

    asyncio.run(scenario())
