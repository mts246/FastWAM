#!/usr/bin/env python3
"""Convert Frank3 rosbag(MCAP) episodes into an EEF (Cartesian) FastWAM LeRobot v2.1 dataset.

Unlike ``convert_frank3_to_lerobot.py`` (which keeps the joint-space q-pos), this
variant uses the end-effector pose recorded live on the
``/franka_robot_state_broadcaster/current_pose`` topic (base-frame O_T_EE), so no
forward kinematics is required. ``Frank3EpisodeDataset.load_episode`` already syncs
that pose to the cam1 frame rate and exposes it as ``ee_pose`` = [T,7] (xyz + quat_xyzw).

State/action are a symmetric 10-D Cartesian representation, matching the frozen
franka_project Cartesian contract ``STATE_NAMES`` (base-frame EEF pose with the
first-two-columns rotation-6D encoding plus a normalized gripper):

    [eef.x, eef.y, eef.z,
     eef.rot6d.col0.x, eef.rot6d.col0.y, eef.rot6d.col0.z,
     eef.rot6d.col1.x, eef.rot6d.col1.y, eef.rot6d.col1.z,
     gripper.closed_0_1]

``action[t] = state[t]`` (absolute-pose behavior cloning; the model predicts the
next ``action_horizon`` absolute EEF poses), exactly like the q-pos converter.

At deployment the EEF FastWAM server outputs this 10-D rot6d action and converts
it back to the 8-D xyz+quat(xyzw)+gripper form required by ``CartesianActionChunk``
(rotation_6d -> matrix -> quaternion), so the existing ``franka_ros`` Cartesian
client path is reused unchanged.

cam1 -> observation.images.front, cam2 -> observation.images.wrist.left.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

DEFAULT_DATA_ROOT = "/ytech_milm/collect_data_103/frank3/20260714/DATA"
DEFAULT_MANIFEST = "/ytech_milm/collect_data_103/frank3/20260714/DATA/manifests/train_passed.yaml"
DEFAULT_OUTPUT = "/m2v_intern/genghaotian/FastWAM/data/lerobot_frank3_eef_20260714"
DEFAULT_TOOLS = "/ytech_milm/collect_data_103/frank3/20260714/DATA/tools"
DEFAULT_INSTRUCTION = "Stack three paper cups."
DEFAULT_FPS = 15
# Robotiq raw gripper joint position bounds used to normalize into [0, 1].
# Open ~ 0.0 rad, fully closed ~ 0.8 rad (observed action range peaks near 0.786).
DEFAULT_GRIPPER_OPEN = 0.0
DEFAULT_GRIPPER_CLOSED = 0.8

EEF_STATE_NAMES = [
    "eef.x",
    "eef.y",
    "eef.z",
    "eef.rot6d.col0.x",
    "eef.rot6d.col0.y",
    "eef.rot6d.col0.z",
    "eef.rot6d.col1.x",
    "eef.rot6d.col1.y",
    "eef.rot6d.col1.z",
    "gripper.closed_0_1",
]

EEF_ACTION_NAMES = [
    "target.x",
    "target.y",
    "target.z",
    "target.rot6d.col0.x",
    "target.rot6d.col0.y",
    "target.rot6d.col0.z",
    "target.rot6d.col1.x",
    "target.rot6d.col1.y",
    "target.rot6d.col1.z",
    "target.gripper.closed_0_1",
]

STATE_DIM = len(EEF_STATE_NAMES)  # 10

CAM_MAP = [
    ("cam1", "observation.images.front"),
    ("cam2", "observation.images.wrist.left"),
]


# ---- rotation helpers (numpy only; matches franka_project geometry.py rot6d) ----
def _normalize_quaternion_xyzw(quaternion: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"quaternion must end with shape (4,), got {q.shape}")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm <= eps):
        raise ValueError("quaternion norm is zero or too small")
    return q / norm


def _enforce_quaternion_continuity(quaternions: np.ndarray) -> np.ndarray:
    """Flip signs along a trajectory so adjacent quaternions stay on one hemisphere."""

    q = _normalize_quaternion_xyzw(quaternions)
    if q.ndim != 2:
        raise ValueError(f"quaternions must have shape [T,4], got {q.shape}")
    out = q.copy()
    for index in range(1, len(out)):
        if float(np.dot(out[index - 1], out[index])) < 0.0:
            out[index] *= -1.0
    return out


def _quaternion_xyzw_to_rotation_6d(quaternion: np.ndarray) -> np.ndarray:
    """Encode xyzw quaternions as the rotation matrix's first two columns (column-major).

    This is byte-for-byte the convention used by franka_project
    (``ros2_contract._quaternion_xyzw_to_rotation_6d`` /
    ``geometry.matrix_to_rotation_6d``), so the deployment side decodes it identically.
    """

    q = _normalize_quaternion_xyzw(quaternion)
    x, y, z, w = np.moveaxis(q, -1, 0)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    # column 0 of the rotation matrix
    c0x = 1.0 - 2.0 * (yy + zz)
    c0y = 2.0 * (xy + wz)
    c0z = 2.0 * (xz - wy)
    # column 1 of the rotation matrix
    c1x = 2.0 * (xy - wz)
    c1y = 1.0 - 2.0 * (xx + zz)
    c1z = 2.0 * (yz + wx)
    return np.stack([c0x, c0y, c0z, c1x, c1y, c1z], axis=-1)


def _ee_pose_to_state(ee_pose: np.ndarray, gripper_raw: np.ndarray, *, open_pos: float, closed_pos: float) -> np.ndarray:
    """[T,7] xyz+quat_xyzw and [T,1] raw gripper -> [T,10] EEF state."""

    ee_pose = np.asarray(ee_pose, dtype=np.float64)
    if ee_pose.ndim != 2 or ee_pose.shape[1] != 7:
        raise ValueError(f"ee_pose must be [T,7], got {ee_pose.shape}")
    position = ee_pose[:, :3]
    quaternion = _enforce_quaternion_continuity(ee_pose[:, 3:7])
    rot6d = _quaternion_xyzw_to_rotation_6d(quaternion)  # [T,6]

    span = float(closed_pos) - float(open_pos)
    if span == 0.0:
        raise ValueError("gripper open and closed positions must differ")
    grip = np.asarray(gripper_raw, dtype=np.float64).reshape(-1, 1)
    grip01 = np.clip((grip - float(open_pos)) / span, 0.0, 1.0)  # [T,1]

    state = np.concatenate([position, rot6d, grip01], axis=1)  # [T,10]
    return state.astype(np.float32)


# ---- stats / video helpers (identical to convert_frank3_to_lerobot.py) --------
def _feature_stats(array: np.ndarray) -> dict:
    return {
        "min": np.min(array, axis=0, keepdims=True).squeeze(0).tolist(),
        "max": np.max(array, axis=0, keepdims=True).squeeze(0).tolist(),
        "mean": np.mean(array, axis=0, keepdims=True).squeeze(0).tolist(),
        "std": np.std(array, axis=0, keepdims=True).squeeze(0).tolist(),
        "count": [int(array.shape[0])],
    }


def _scalar_stats(array: np.ndarray) -> dict:
    a = array.reshape(-1, 1)
    return {
        "min": np.min(a, axis=0).tolist(),
        "max": np.max(a, axis=0).tolist(),
        "mean": np.mean(a, axis=0).tolist(),
        "std": np.std(a, axis=0).tolist(),
        "count": [int(a.shape[0])],
    }


def _image_stats(frames: np.ndarray, max_samples: int = 300) -> dict:
    t = frames.shape[0]
    if t > max_samples:
        idx = np.linspace(0, t - 1, max_samples).astype(int)
        sample = frames[idx]
    else:
        sample = frames
    sample = sample.astype(np.float64) / 255.0
    per_ch = lambda fn: fn(sample, axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
    return {
        "min": per_ch(np.min),
        "max": per_ch(np.max),
        "mean": per_ch(np.mean),
        "std": per_ch(np.std),
        "count": [int(sample.shape[0])],
    }


def _encode_video(frames: np.ndarray, out_path: Path, fps: int) -> None:
    """frames: [T,H,W,3] uint8 RGB -> CFR mp4 (libx264, all-intra, yuv420p).

    Frames are streamed straight into ffmpeg via a rawvideo stdin pipe, avoiding
    the per-frame PNG write/read round-trip (the dominant cost of the old path).
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"frames must be [T,H,W,3], got {frames.shape}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames.shape
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-g", "1",
        "-r", str(fps),
        str(out_path),
    ]
    frames = np.ascontiguousarray(frames, dtype=np.uint8)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for frame in frames:  # frame-by-frame keeps peak memory bounded
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed (exit {ret}) writing {out_path}")


def _scan_data_root(data_root: str, *, include_warn: bool) -> list[dict]:
    """Build an episode list directly from a DATA/ dir of run_*/*.mcap bags.

    Skips runs marked VALIDATION_FAIL.json; WARN runs are included unless
    ``include_warn`` is False. This is an alternative to --manifest when you want
    to point straight at the raw collection directory.
    """

    root = Path(data_root)
    if not root.is_dir():
        raise NotADirectoryError(f"--data-root is not a directory: {root}")
    episodes: list[dict] = []
    for run_dir in sorted(p for p in root.glob("run_*") if p.is_dir()):
        if (run_dir / "VALIDATION_FAIL.json").exists():
            continue
        if not include_warn and (run_dir / "VALIDATION_WARN.json").exists():
            continue
        mcaps = sorted(p.name for p in run_dir.glob("*.mcap"))
        if not mcaps:
            continue
        episodes.append({"episode_id": run_dir.name, "path": str(run_dir), "mcap_files": mcaps})
    if not episodes:
        raise RuntimeError(f"No usable run_*/*.mcap episodes found under {root}")
    return episodes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None,
                    help="Raw collection dir containing run_*/*.mcap. When set, episodes are "
                         "scanned directly from here (VALIDATION_FAIL runs skipped) instead of "
                         f"--manifest. Example: {DEFAULT_DATA_ROOT}")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST,
                    help="PASS/WARN manifest yaml (used only when --data-root is not given).")
    ap.add_argument("--include-warn", action="store_true",
                    help="With --data-root, also include VALIDATION_WARN runs (default: skip them).")
    ap.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    ap.add_argument("--tools-dir", default=DEFAULT_TOOLS)
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--fps", type=int, default=DEFAULT_FPS)
    ap.add_argument("--gripper-open", type=float, default=DEFAULT_GRIPPER_OPEN,
                    help="Raw gripper joint position mapped to closed_0_1=0 (open).")
    ap.add_argument("--gripper-closed", type=float, default=DEFAULT_GRIPPER_CLOSED,
                    help="Raw gripper joint position mapped to closed_0_1=1 (closed).")
    ap.add_argument("--limit", type=int, default=None, help="only convert first N episodes (debug)")
    args = ap.parse_args()

    sys.path.insert(0, args.tools_dir)
    from frank3_dataset import Frank3EpisodeDataset  # noqa: E402

    out_root = Path(args.output_dir)
    if out_root.exists():
        raise FileExistsError(f"Output dir already exists: {out_root}. Remove it first.")
    (out_root / "meta").mkdir(parents=True)
    (out_root / "data" / "chunk-000").mkdir(parents=True)

    if args.data_root is not None:
        episodes = _scan_data_root(args.data_root, include_warn=args.include_warn)
        ds = Frank3EpisodeDataset(episodes)
        print(f"[frank3->lerobot-eef] input: --data-root {args.data_root} ({len(ds)} episodes)")
    else:
        ds = Frank3EpisodeDataset.from_manifest(args.manifest)
        print(f"[frank3->lerobot-eef] input: --manifest {args.manifest} ({len(ds)} episodes)")
    n_ep = len(ds) if args.limit is None else min(args.limit, len(ds))
    print(f"[frank3->lerobot-eef] episodes to convert: {n_ep} (total: {len(ds)})")

    episodes_meta = []
    episodes_stats = []
    global_index = 0
    total_frames = 0

    for ep_idx in tqdm(range(n_ep), desc="episodes"):
        sample = ds[ep_idx]
        ee_pose = np.asarray(sample["ee_pose"], dtype=np.float64)   # [T,7] xyz+quat_xyzw
        gripper = np.asarray(sample["gripper"], dtype=np.float64)   # [T,1] raw
        cam1 = np.asarray(sample["images"]["cam1"])                 # [T,H,W,3] uint8
        cam2 = np.asarray(sample["images"]["cam2"])
        t = ee_pose.shape[0]
        if t < 2:
            print(f"  skip episode {ep_idx} (T={t})")
            continue

        state = _ee_pose_to_state(
            ee_pose, gripper, open_pos=args.gripper_open, closed_pos=args.gripper_closed
        )  # [T,10]
        action = state.copy()

        frame_index = np.arange(t, dtype=np.int64)
        timestamp = (frame_index / float(args.fps)).astype(np.float32)
        episode_index = np.full(t, ep_idx, dtype=np.int64)
        index = np.arange(global_index, global_index + t, dtype=np.int64)
        task_index = np.zeros(t, dtype=np.int64)

        # --- parquet ---
        table = pa.table({
            "action": pa.array(list(action), type=pa.list_(pa.float32())),
            "observation.state": pa.array(list(state), type=pa.list_(pa.float32())),
            "timestamp": pa.array(timestamp, type=pa.float32()),
            "frame_index": pa.array(frame_index, type=pa.int64()),
            "episode_index": pa.array(episode_index, type=pa.int64()),
            "index": pa.array(index, type=pa.int64()),
            "task_index": pa.array(task_index, type=pa.int64()),
        })
        pq.write_table(table, out_root / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")

        # --- videos ---
        cam_frames = {"cam1": cam1, "cam2": cam2}
        for src_key, vid_key in CAM_MAP:
            _encode_video(
                cam_frames[src_key],
                out_root / "videos" / "chunk-000" / vid_key / f"episode_{ep_idx:06d}.mp4",
                args.fps,
            )

        # --- stats ---
        ep_stats = {
            "action": _feature_stats(action),
            "observation.state": _feature_stats(state),
            "observation.images.front": _image_stats(cam1),
            "observation.images.wrist.left": _image_stats(cam2),
            "timestamp": _scalar_stats(timestamp.astype(np.float64)),
            "frame_index": _scalar_stats(frame_index.astype(np.float64)),
            "episode_index": _scalar_stats(episode_index.astype(np.float64)),
            "index": _scalar_stats(index.astype(np.float64)),
            "task_index": _scalar_stats(task_index.astype(np.float64)),
        }
        episodes_stats.append({"episode_index": ep_idx, "stats": ep_stats})
        episodes_meta.append({"episode_index": ep_idx, "tasks": [args.instruction], "length": t})

        global_index += t
        total_frames += t

    n_written = len(episodes_meta)

    with (out_root / "meta" / "tasks.jsonl").open("w") as f:
        f.write(json.dumps({"task_index": 0, "task": args.instruction}) + "\n")

    with (out_root / "meta" / "episodes.jsonl").open("w") as f:
        for e in episodes_meta:
            f.write(json.dumps(e) + "\n")

    with (out_root / "meta" / "episodes_stats.jsonl").open("w") as f:
        for e in episodes_stats:
            f.write(json.dumps(e) + "\n")

    video_info = {
        "video.height": 480,
        "video.width": 640,
        "video.codec": "h264",
        "video.pix_fmt": "yuv420p",
        "video.is_depth_map": False,
        "video.fps": args.fps,
        "video.channels": 3,
        "has_audio": False,
        "video.g": 1,
    }

    def _video_feature():
        return {
            "dtype": "video",
            "shape": [480, 640, 3],
            "names": ["height", "width", "channels"],
            "info": dict(video_info),
        }

    features = {
        "action": {"dtype": "float32", "names": EEF_ACTION_NAMES, "shape": [STATE_DIM]},
        "observation.state": {"dtype": "float32", "names": EEF_STATE_NAMES, "shape": [STATE_DIM]},
        "observation.images.front": _video_feature(),
        "observation.images.wrist.left": _video_feature(),
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }

    info = {
        "codebase_version": "v2.1",
        "robot_type": "fr3",
        "total_episodes": n_written,
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": n_written * len(CAM_MAP),
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": args.fps,
        "splits": {"train": f"0:{n_written}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    with (out_root / "meta" / "info.json").open("w") as f:
        json.dump(info, f, indent=4)

    print(f"[frank3->lerobot-eef] done: {n_written} episodes, {total_frames} frames")
    print(f"  output: {out_root}")
    print(f"  state/action dim: {STATE_DIM} (xyz + rot6d + gripper_0_1)")
    print(f"  parquet: {len(list((out_root / 'data').rglob('*.parquet')))}")
    print(f"  videos:  {len(list((out_root / 'videos').rglob('*.mp4')))} (expect {n_written * len(CAM_MAP)})")


if __name__ == "__main__":
    main()
