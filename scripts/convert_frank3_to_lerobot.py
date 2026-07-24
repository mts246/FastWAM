#!/usr/bin/env python3
"""Convert Frank3 rosbag(MCAP) episodes into a FastWAM-ready LeRobot v2.1 dataset.

State/action are joint-space 8-D: [qpos(7), gripper(1)], action[t] = state[t].
cam1 -> observation.images.front, cam2 -> observation.images.wrist.left.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

DEFAULT_MANIFEST = "/ytech_milm/collect_data_103/frank3/20260714/DATA/manifests/train_passed.yaml"
DEFAULT_OUTPUT = "/m2v_intern/genghaotian/FastWAM/data/lerobot_frank3_20260714"
DEFAULT_TOOLS = "/ytech_milm/collect_data_103/frank3/20260714/DATA/tools"
DEFAULT_INSTRUCTION = "Stack three paper cups."
DEFAULT_FPS = 15

FR3_JOINT_NAMES = [
    "fr3_joint1.pos",
    "fr3_joint2.pos",
    "fr3_joint3.pos",
    "fr3_joint4.pos",
    "fr3_joint5.pos",
    "fr3_joint6.pos",
    "gripper.pos",
]

CAM_MAP = [
    ("cam1", "observation.images.front"),
    ("cam2", "observation.images.wrist.left"),
]


def _feature_stats(array: np.ndarray) -> dict:
    """min/max/mean/std over axis 0 (keepdims) + count, matching compute_stats.py."""
    return {
        "min": np.min(array, axis=0, keepdims=True).squeeze(0).tolist(),
        "max": np.max(array, axis=0, keepdims=True).squeeze(0).tolist(),
        "mean": np.mean(array, axis=0, keepdims=True).squeeze(0).tolist(),
        "std": np.std(array, axis=0, keepdims=True).squeeze(0).tolist(),
        "count": [int(array.shape[0])],
    }


def _scalar_stats(array: np.ndarray) -> dict:
    """For 1-D columns (timestamp, frame_index, ...) -> stats shape (1,)."""
    a = array.reshape(-1, 1)
    return {
        "min": np.min(a, axis=0).tolist(),
        "max": np.max(a, axis=0).tolist(),
        "mean": np.mean(a, axis=0).tolist(),
        "std": np.std(a, axis=0).tolist(),
        "count": [int(a.shape[0])],
    }


def _image_stats(frames: np.ndarray, max_samples: int = 300) -> dict:
    """frames: [T,H,W,3] uint8 -> per-channel stats normalized to [0,1], shape (3,1,1)."""
    t = frames.shape[0]
    if t > max_samples:
        idx = np.linspace(0, t - 1, max_samples).astype(int)
        sample = frames[idx]
    else:
        sample = frames
    sample = sample.astype(np.float64) / 255.0  # [N,H,W,3]
    per_ch = lambda fn: fn(sample, axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
    return {
        "min": per_ch(np.min),
        "max": per_ch(np.max),
        "mean": per_ch(np.mean),
        "std": per_ch(np.std),
        "count": [int(sample.shape[0])],
    }


def _encode_video(frames: np.ndarray, out_path: Path, fps: int) -> None:
    """frames: [T,H,W,3] uint8 -> CFR mp4 (libx264, all-intra, yuv420p)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for i, fr in enumerate(frames):
            Image.fromarray(fr).save(tmp_dir / f"frame_{i:06d}.png")
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(fps),
            "-i", str(tmp_dir / "frame_%06d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-g", "1",
            "-r", str(fps),
            str(out_path),
        ]
        subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    ap.add_argument("--tools-dir", default=DEFAULT_TOOLS)
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--fps", type=int, default=DEFAULT_FPS)
    ap.add_argument("--limit", type=int, default=None, help="only convert first N episodes (debug)")
    args = ap.parse_args()

    sys.path.insert(0, args.tools_dir)
    from frank3_dataset import Frank3EpisodeDataset  # noqa: E402

    out_root = Path(args.output_dir)
    if out_root.exists():
        raise FileExistsError(f"Output dir already exists: {out_root}. Remove it first.")
    (out_root / "meta").mkdir(parents=True)
    (out_root / "data" / "chunk-000").mkdir(parents=True)

    ds = Frank3EpisodeDataset.from_manifest(args.manifest)
    n_ep = len(ds) if args.limit is None else min(args.limit, len(ds))
    print(f"[frank3->lerobot] episodes to convert: {n_ep} (total in manifest: {len(ds)})")

    episodes_meta = []
    episodes_stats = []
    global_index = 0
    total_frames = 0

    for ep_idx in tqdm(range(n_ep), desc="episodes"):
        sample = ds[ep_idx]
        qpos = np.asarray(sample["qpos"], dtype=np.float32)      # [T,7]
        gripper = np.asarray(sample["gripper"], dtype=np.float32)  # [T,1]
        cam1 = np.asarray(sample["images"]["cam1"])              # [T,H,W,3] uint8
        cam2 = np.asarray(sample["images"]["cam2"])
        t = qpos.shape[0]
        if t < 2:
            print(f"  skip episode {ep_idx} (T={t})")
            continue

        state = np.concatenate([qpos, gripper], axis=1).astype(np.float32)  # [T,8]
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

    # --- meta/tasks.jsonl ---
    with (out_root / "meta" / "tasks.jsonl").open("w") as f:
        f.write(json.dumps({"task_index": 0, "task": args.instruction}) + "\n")

    # --- meta/episodes.jsonl ---
    with (out_root / "meta" / "episodes.jsonl").open("w") as f:
        for e in episodes_meta:
            f.write(json.dumps(e) + "\n")

    # --- meta/episodes_stats.jsonl ---
    with (out_root / "meta" / "episodes_stats.jsonl").open("w") as f:
        for e in episodes_stats:
            f.write(json.dumps(e) + "\n")

    # --- meta/info.json ---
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
        "action": {"dtype": "float32", "names": FR3_JOINT_NAMES, "shape": [8]},
        "observation.state": {"dtype": "float32", "names": FR3_JOINT_NAMES, "shape": [8]},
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

    print(f"[frank3->lerobot] done: {n_written} episodes, {total_frames} frames")
    print(f"  output: {out_root}")
    print(f"  parquet: {len(list((out_root / 'data').rglob('*.parquet')))}")
    print(f"  videos:  {len(list((out_root / 'videos').rglob('*.mp4')))} (expect {n_written * len(CAM_MAP)})")


if __name__ == "__main__":
    main()
