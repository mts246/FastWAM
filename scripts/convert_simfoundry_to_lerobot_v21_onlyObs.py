#!/usr/bin/env python3
"""Convert simFoundry Franka HDF5 trajectories into LeRobot v2.1 using only observations.

This variant aligns action construction with the converted real-robot mix3 data:

  observation.state[t] = concat(obs/qpos[t], obs/gripper[t])
  action[t]             = observation.state[t + 1]
  action[T - 1]         = observation.state[T - 1]

The source HDF5 ``actions`` dataset is intentionally not read. Images, rewards,
instructions, metadata, output layout, and CLI arguments are handled by
``convert_simfoundry_to_lerobot_v21.py``.

Usage:
  python scripts/convert_simfoundry_to_lerobot_v21_onlyObs.py \
      --src /path/to/simfoundry_hdf5 \
      --dst /path/to/output_lerobot_v21
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import h5py
import numpy as np

import convert_simfoundry_to_lerobot_v21 as converter


def read_trajectory_only_obs(path: Path) -> Dict[str, Any]:
    """Read a trajectory and construct every action from the next observation."""
    with h5py.File(path, "r") as f:
        g = f[converter.DEMO_GROUP]
        qpos = np.asarray(g["obs/qpos"][:], dtype=np.float32)
        gripper = np.asarray(g["obs/gripper"][:], dtype=np.float32)
        head = [bytes(b) for b in g["obs/head_jpeg"][:]]
        wrist = [bytes(b) for b in g["obs/wrist_jpeg"][:]]
        reward = np.asarray(g["rewards"][:], dtype=np.float32)
        instruction = g.attrs.get("instruction", None)
        if isinstance(instruction, bytes):
            instruction = instruction.decode("utf-8")

    if gripper.ndim == 1:
        gripper = gripper[:, None]
    state = np.concatenate([qpos, gripper], axis=1).astype(np.float32)
    if len(state) == 0:
        raise ValueError(f"{path.name}: empty trajectory")

    action = np.concatenate([state[1:], state[-1:]], axis=0).astype(np.float32)

    lengths = {len(state), len(action), len(head), len(wrist), len(reward)}
    if len(lengths) != 1:
        raise ValueError(
            f"{path.name}: inconsistent lengths state/action/head/wrist/reward={lengths}"
        )
    return {
        "state": state,
        "action": action,
        "head": head,
        "wrist": wrist,
        "reward": reward,
        "length": len(state),
        "instruction": str(instruction) if instruction is not None else None,
    }


def main() -> None:
    converter.main(trajectory_reader=read_trajectory_only_obs, description=__doc__)


if __name__ == "__main__":
    main()
