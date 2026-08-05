#!/usr/bin/env python3
"""Convert a LeRobot-style image dataset (parquet-embedded images) into a
FastWAM-ready LeRobot v2.1 video dataset.

Source layout (input, e.g. mix3_0804_train):
  meta/info.json          features use short keys: image, wrist_image, state, actions
  meta/tasks.jsonl
  meta/episodes.jsonl
  data/chunk-XXX/episode_NNNNNN.parquet   images embedded as parquet columns

Target layout (output, FastWAM v2.1, matches convert_frank3_to_lerobot.py):
  meta/info.json          features renamed: observation.images.front, observation.images.wrist.left, observation.state, action
  meta/tasks.jsonl
  meta/episodes.jsonl
  meta/episodes_stats.jsonl
  data/chunk-XXX/episode_NNNNNN.parquet   state/action kept; image columns dropped
  videos/chunk-XXX/{video_key}/episode_NNNNNN.mp4   per-episode mp4 (h264, all-intra)

Key mapping (configurable via --key-map):
  state            -> observation.state
  actions          -> action
  image            -> observation.images.front
  wrist_image      -> observation.images.wrist.left

Usage:
  python scripts/convert_mix3_to_lerobot_v21.py \
      --src /m2v_intern/genghaotian/datasets/frank3/mix3_0804_train \
      --dst /m2v_intern/genghaotian/FastWAM/data/lerobot_frank3_mix3_0804

Notes:
- Requires ffmpeg on PATH.
- Parquet image columns are expected to be stored as dict structs with a "bytes" field
  (raw JPEG/PNG bytes) and possibly "path"/"timestamp". We decode via PIL.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

CHUNK_SIZE = 1000

DEFAULT_KEY_MAP = {
    "state": "observation.state",
    "actions": "action",
    "image": "observation.images.front",
    "wrist_image": "observation.images.wrist.left",
}

DEFAULT_IMAGE_KEYS = ["image", "wrist_image"]


def load_jsonl(path: Path) -> List[dict]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path: Path, records: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def to_python(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python(v) for v in obj]
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def decode_image_cell(cell: Any) -> np.ndarray:
    """Decode a parquet image cell into [H,W,3] uint8. Accepts dict with 'bytes',
    raw bytes, or pyarrow scalar wrapping bytes."""
    raw: Optional[bytes] = None
    if isinstance(cell, dict):
        raw = cell.get("bytes") or cell.get("path")
        if isinstance(raw, str):
            with open(raw, "rb") as f:
                raw = f.read()
    elif isinstance(cell, (bytes, bytearray)):
        raw = bytes(cell)
    elif cell is not None and hasattr(cell, "as_py"):
        v = cell.as_py()
        if isinstance(v, dict):
            raw = v.get("bytes") or v.get("path")
            if isinstance(raw, str):
                with open(raw, "rb") as f:
                    raw = f.read()
        else:
            raw = v
    if raw is None:
        raise ValueError("image cell has no decodable bytes")
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def encode_video(frames: List[np.ndarray], out_path: Path, fps: int) -> None:
    """frames: list of [H,W,3] uint8 -> CFR mp4 (libx264, all-intra, yuv420p)."""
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


def feature_stats(array: np.ndarray) -> dict:
    a = np.asarray(array, dtype=np.float64)
    return {
        "min": np.min(a, axis=0).tolist(),
        "max": np.max(a, axis=0).tolist(),
        "mean": np.mean(a, axis=0).tolist(),
        "std": np.std(a, axis=0).tolist(),
        "count": [int(a.shape[0])],
    }


def scalar_stats(array: np.ndarray) -> dict:
    a = np.asarray(array, dtype=np.float64).reshape(-1, 1)
    return {
        "min": np.min(a, axis=0).tolist(),
        "max": np.max(a, axis=0).tolist(),
        "mean": np.mean(a, axis=0).tolist(),
        "std": np.std(a, axis=0).tolist(),
        "count": [int(a.shape[0])],
    }


def image_stats(frames: List[np.ndarray], max_samples: int = 300) -> dict:
    n = len(frames)
    if n == 0:
        return {"min": [], "max": [], "mean": [], "std": [], "count": [0]}
    if n > max_samples:
        idx = np.linspace(0, n - 1, max_samples).astype(int)
        sample = np.stack([frames[i] for i in idx])
    else:
        sample = np.stack(frames)
    sample = sample.astype(np.float64) / 255.0
    per_ch = lambda fn: fn(sample, axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
    return {
        "min": per_ch(np.min),
        "max": per_ch(np.max),
        "mean": per_ch(np.mean),
        "std": per_ch(np.std),
        "count": [int(sample.shape[0])],
    }


def build_target_info(
    src_info: dict,
    n_episodes: int,
    total_frames: int,
    key_map: Dict[str, str],
    image_keys: List[str],
    fps: int,
) -> dict:
    video_info = {
        "video.height": 480,
        "video.width": 640,
        "video.codec": "h264",
        "video.pix_fmt": "yuv420p",
        "video.is_depth_map": False,
        "video.fps": fps,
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

    src_features = src_info["features"]
    features: Dict[str, Any] = {}

    for src_key, dst_key in key_map.items():
        if src_key not in src_features:
            continue
        ft = src_features[src_key]
        if src_key in image_keys:
            features[dst_key] = _video_feature()
        else:
            ft = dict(ft)
            ft.pop("info", None)
            features[dst_key] = ft

    for k in ["timestamp", "frame_index", "episode_index", "index", "task_index"]:
        if k in src_features:
            features[k] = src_features[k]

    return {
        "codebase_version": "v2.1",
        "robot_type": src_info.get("robot_type", "fr3"),
        "total_episodes": n_episodes,
        "total_frames": total_frames,
        "total_tasks": src_info.get("total_tasks", 0),
        "total_videos": n_episodes * len(image_keys),
        "total_chunks": (n_episodes + CHUNK_SIZE - 1) // CHUNK_SIZE,
        "chunks_size": CHUNK_SIZE,
        "fps": fps,
        "splits": {"train": f"0:{n_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source image-format LeRobot dataset")
    ap.add_argument("--dst", required=True, help="Destination v2.1 video dataset")
    ap.add_argument("--fps", type=int, default=None, help="Override fps (default: from src info.json)")
    ap.add_argument("--limit", type=int, default=None, help="Only convert first N episodes (debug)")
    image_keys_default = ",".join(DEFAULT_IMAGE_KEYS)
    ap.add_argument(
        "--image-keys", default=image_keys_default,
        help="Comma-separated source image column keys to extract as videos",
    )
    ap.add_argument(
        "--key-map", default=None,
        help="JSON string overriding src->dst key mapping",
    )
    args = ap.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    if dst.exists():
        raise FileExistsError(f"Output dir already exists: {dst}. Remove it first.")

    image_keys = [k.strip() for k in args.image_keys.split(",") if k.strip()]
    key_map = dict(DEFAULT_KEY_MAP)
    if args.key_map:
        key_map.update(json.loads(args.key_map))

    src_info = json.loads((src / "meta" / "info.json").read_text())
    fps = args.fps or int(src_info.get("fps", 30))
    total_episodes = int(src_info["total_episodes"])

    print(f"[mix3->v2.1] src={src}")
    print(f"[mix3->v2.1] dst={dst}")
    print(f"[mix3->v2.1] fps={fps}  episodes={total_episodes}  image_keys={image_keys}")
    print(f"[mix3->v2.1] key_map={key_map}")

    tasks = load_jsonl(src / "meta" / "tasks.jsonl")
    episodes_meta = load_jsonl(src / "meta" / "episodes.jsonl")
    episodes_meta.sort(key=lambda r: r["episode_index"])
    if args.limit is not None:
        episodes_meta = episodes_meta[: args.limit]

    (dst / "meta").mkdir(parents=True)
    (dst / "data" / "chunk-000").mkdir(parents=True)

    episodes_stats: List[dict] = []
    global_index = 0
    total_frames = 0

    for ep in episodes_meta:
        eidx = int(ep["episode_index"])
        ep_chunk = eidx // CHUNK_SIZE
        src_parq = src / "data" / f"chunk-{ep_chunk:03d}" / f"episode_{eidx:06d}.parquet"
        if not src_parq.exists():
            print(f"  [skip] missing parquet for episode {eidx}: {src_parq}")
            continue
        tbl = pq.read_table(src_parq)
        cols = tbl.column_names
        n = tbl.num_rows

        state_arr = None
        action_arr = None
        if "state" in cols:
            state_arr = np.stack(tbl.column("state").to_pylist()).astype(np.float32)
        if "actions" in cols:
            action_arr = np.stack(tbl.column("actions").to_pylist()).astype(np.float32)

        frame_index = tbl.column("frame_index").to_pylist() if "frame_index" in cols else list(range(n))
        frame_index = np.asarray(frame_index, dtype=np.int64)
        episode_index_col = np.asarray(tbl.column("episode_index").to_pylist(), dtype=np.int64) if "episode_index" in cols else np.full(n, eidx, dtype=np.int64)
        task_index_col = np.asarray(tbl.column("task_index").to_pylist(), dtype=np.int64) if "task_index" in cols else np.zeros(n, dtype=np.int64)
        timestamp_col = np.asarray(tbl.column("timestamp").to_pylist(), dtype=np.float32) if "timestamp" in cols else (frame_index / float(fps)).astype(np.float32)
        index_col = np.arange(global_index, global_index + n, dtype=np.int64)

        new_cols: Dict[str, pa.Array] = {
            "timestamp": pa.array(timestamp_col.tolist(), type=pa.float32()),
            "frame_index": pa.array(frame_index.tolist(), type=pa.int64()),
            "episode_index": pa.array(episode_index_col.tolist(), type=pa.int64()),
            "index": pa.array(index_col.tolist(), type=pa.int64()),
            "task_index": pa.array(task_index_col.tolist(), type=pa.int64()),
        }
        if state_arr is not None:
            new_cols["observation.state"] = pa.array(state_arr.tolist(), type=pa.list_(pa.float32()))
        if action_arr is not None:
            new_cols["action"] = pa.array(action_arr.tolist(), type=pa.list_(pa.float32()))

        out_table = pa.table(new_cols)
        out_parq = dst / "data" / f"chunk-{ep_chunk:03d}" / f"episode_{eidx:06d}.parquet"
        out_parq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(out_table.replace_schema_metadata({}), out_parq)

        for img_key in image_keys:
            if img_key not in cols:
                print(f"  [warn] image column '{img_key}' not in episode {eidx}, skipping video")
                continue
            cells = tbl.column(img_key).to_pylist()
            frames = [decode_image_cell(c) for c in cells]
            dst_key = key_map.get(img_key, img_key)
            out_mp4 = dst / "videos" / f"chunk-{ep_chunk:03d}" / dst_key / f"episode_{eidx:06d}.mp4"
            encode_video(frames, out_mp4, fps)

        ep_stats: Dict[str, Any] = {}
        if state_arr is not None:
            ep_stats["observation.state"] = feature_stats(state_arr)
        if action_arr is not None:
            ep_stats["action"] = feature_stats(action_arr)
        for img_key in image_keys:
            if img_key in cols:
                dst_key = key_map.get(img_key, img_key)
                cells = tbl.column(img_key).to_pylist()
                frames = [decode_image_cell(c) for c in cells]
                ep_stats[dst_key] = image_stats(frames)
        for k, arr in [
            ("timestamp", timestamp_col),
            ("frame_index", frame_index),
            ("episode_index", episode_index_col),
            ("index", index_col),
            ("task_index", task_index_col),
        ]:
            ep_stats[k] = scalar_stats(arr)
        episodes_stats.append({"episode_index": eidx, "stats": ep_stats})

        total_frames += n
        global_index += n
        print(f"  episode {eidx}: {n} frames, state={state_arr.shape if state_arr is not None else None}")

    n_written = len(episodes_stats)

    write_jsonl(dst / "meta" / "tasks.jsonl", tasks)
    write_jsonl(dst / "meta" / "episodes.jsonl", [
        {"episode_index": int(e["episode_index"]),
         "tasks": e.get("tasks", []),
         "length": int(e.get("length", 0))}
        for e in episodes_meta if int(e["episode_index"]) in {s["episode_index"] for s in episodes_stats}
    ])
    write_jsonl(dst / "meta" / "episodes_stats.jsonl", episodes_stats)

    info = build_target_info(src_info, n_written, total_frames, key_map, image_keys, fps)
    (dst / "meta" / "info.json").write_text(json.dumps(info, indent=4))

    print(f"[mix3->v2.1] DONE: {n_written} episodes, {total_frames} frames")
    print(f"  output: {dst}")
    print(f"  parquet: {len(list((dst / 'data').rglob('*.parquet')))}")
    print(f"  videos:  {len(list((dst / 'videos').rglob('*.mp4')))} (expect {n_written * len(image_keys)})")


if __name__ == "__main__":
    main()
