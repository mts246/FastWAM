#!/usr/bin/env python3
"""Convert simFoundry Franka hdf5 trajectories into a FastWAM-ready LeRobot v2.1
video dataset, matching the layout produced by convert_mix3_to_lerobot_v21.py.

Source layout (input):
  manifest.jsonl                                   one row per attempt (accepted/rejected)
  traj_<date>_<time>_a<NNNN>e<E>_<T>steps.hdf5     data/demo_0/{actions,rewards,dones,obs/*}

  obs/qpos        [T,7]   joint positions
  obs/gripper     [T,1]   gripper opening
  obs/head_jpeg   [T]     JPEG bytes, 640x480
  obs/wrist_jpeg  [T]     JPEG bytes, 640x480
  actions         [T,8]   next-state targets (qpos + gripper)

Target layout (output, FastWAM v2.1):
  meta/info.json          observation.state / action / observation.images.{front,wrist.left}
  meta/tasks.jsonl
  meta/episodes.jsonl
  meta/episodes_stats.jsonl
  data/chunk-XXX/episode_NNNNNN.parquet
  videos/chunk-XXX/{video_key}/episode_NNNNNN.mp4
  simfoundry_source.jsonl  episode_index -> source file + manifest metadata

Key mapping:
  obs/qpos + obs/gripper  -> observation.state        (8-dim)
  actions                 -> action                   (8-dim)
  obs/head_jpeg           -> observation.images.front
  obs/wrist_jpeg          -> observation.images.wrist.left

All accepted trajectories are converted, including the ~2 renders per trajectory
that share identical actions/qpos/gripper and differ only by render noise. Each
render becomes its own episode; simfoundry_source.jsonl records traj_id and
n_renders so duplicates can be identified or filtered later.

Usage:
  python scripts/convert_simfoundry_to_lerobot_v21.py \
      --src /m2v_intern/zhanglan/data/simFoundry/franka/train150 \
      --dst /m2v_intern/genghaotian/FastWAM/data/lerobot_simfoundry_franka_train150

Notes:
- Requires ffmpeg on PATH. JPEG bytes are piped straight into ffmpeg (mjpeg
  demuxer), so frames are never fully decoded during video encoding.
- --task defaults to "pick up the cup", which matches tasks.jsonl of
  lerobot_frank3_mix3_0804, so the existing T5 embedding cache can be reused.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

CHUNK_SIZE = 1000
DEMO_GROUP = "data/demo_0"
DEFAULT_TASK = "pick up the cup"
FRONT_KEY = "observation.images.front"
WRIST_KEY = "observation.images.wrist.left"
IMAGE_KEYS = [FRONT_KEY, WRIST_KEY]
TRAJ_RE = re.compile(r"^traj_(\d+)_(\d+)_(a(\d+)e(\d+)_(\d+)steps)\.hdf5$")


def parse_args(description: str | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description or __doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="simFoundry directory holding *.hdf5 + manifest.jsonl")
    ap.add_argument("--dst", required=True, help="Destination v2.1 video dataset")
    ap.add_argument("--task", default=None,
                    help="Task instruction override; default reads the 'instruction' attr of "
                         "each hdf5 demo, falling back to 'pick up the cup' when absent")
    ap.add_argument("--fps", type=int, default=30, help="Frame rate (default 30, matches preview mp4)")
    ap.add_argument("--limit", type=int, default=None, help="Only convert first N trajectories (debug)")
    ap.add_argument("--stats-frames", type=int, default=32,
                    help="Frames sampled per episode for image stats (default 32)")
    ap.add_argument(
        "--zero-closed-gripper-threshold",
        type=float,
        default=None,
        metavar="VALUE",
        help="Replace action gripper values <= VALUE with the hard-close command 0. "
             "This is opt-in; 0.2 is an aggressive setting for thin objects.",
    )
    return ap.parse_args()


def write_jsonl(path: Path, records: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def collect_all(src: Path) -> List[Tuple[str, int, Path]]:
    """List every hdf5 file, ordered by (attempt, env, timestamp).

    Returns (traj_id, n_renders, path); n_renders is how many files share the
    same trajectory id, so duplicate renders stay identifiable downstream.
    """
    entries: List[Tuple[int, int, str, str, Path]] = []
    for path in sorted(src.glob("*.hdf5")):
        m = TRAJ_RE.match(path.name)
        if m is None:
            print(f"  [warn] unrecognized filename, skipped: {path.name}")
            continue
        entries.append((int(m.group(4)), int(m.group(5)),
                        m.group(1) + m.group(2), m.group(3), path))

    counts: Dict[str, int] = {}
    for _, _, _, traj_id, _ in entries:
        counts[traj_id] = counts.get(traj_id, 0) + 1

    entries.sort(key=lambda e: (e[0], e[1], e[2]))
    n_dup_traj = sum(1 for v in counts.values() if v > 1)
    print(f"[collect] {len(entries)} files -> {len(entries)} episodes "
          f"({len(counts)} unique trajectory ids, {n_dup_traj} of them have multiple renders)")
    return [(traj_id, counts[traj_id], path) for _, _, _, traj_id, path in entries]


def load_manifest(src: Path) -> Dict[str, dict]:
    path = src / "manifest.jsonl"
    if not path.is_file():
        print(f"  [warn] manifest.jsonl not found at {path}")
        return {}
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("file"):
                out[row["file"]] = row
    return out


def read_trajectory(path: Path) -> Dict[str, Any]:
    with h5py.File(path, "r") as f:
        g = f[DEMO_GROUP]
        qpos = np.asarray(g["obs/qpos"][:], dtype=np.float32)
        gripper = np.asarray(g["obs/gripper"][:], dtype=np.float32)
        action = np.asarray(g["actions"][:], dtype=np.float32)
        head = [bytes(b) for b in g["obs/head_jpeg"][:]]
        wrist = [bytes(b) for b in g["obs/wrist_jpeg"][:]]
        reward = np.asarray(g["rewards"][:], dtype=np.float32)
        instruction = g.attrs.get("instruction", None)
        if isinstance(instruction, bytes):
            instruction = instruction.decode("utf-8")

    if gripper.ndim == 1:
        gripper = gripper[:, None]
    state = np.concatenate([qpos, gripper], axis=1).astype(np.float32)

    lengths = {len(state), len(action), len(head), len(wrist)}
    if len(lengths) != 1:
        raise ValueError(f"{path.name}: inconsistent lengths state/action/head/wrist={lengths}")
    return {"state": state, "action": action, "head": head, "wrist": wrist,
            "reward": reward, "length": len(state),
            "instruction": str(instruction) if instruction is not None else None}


def encode_jpegs_to_mp4(jpegs: List[bytes], out_path: Path, fps: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "1", "-r", str(fps),
        str(out_path),
    ]
    proc = subprocess.run(cmd, input=b"".join(jpegs), stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path}:\n{proc.stderr.decode(errors='replace')}")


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


def image_stats(jpegs: List[bytes], max_samples: int) -> dict:
    n = len(jpegs)
    if n == 0:
        return {"min": [], "max": [], "mean": [], "std": [], "count": [0]}
    idx = np.linspace(0, n - 1, min(n, max_samples)).astype(int)

    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    total = np.zeros(3)
    total_sq = np.zeros(3)
    n_pixels = 0
    for i in idx:
        arr = np.asarray(Image.open(io.BytesIO(jpegs[int(i)])).convert("RGB"),
                         dtype=np.float64) / 255.0
        flat = arr.reshape(-1, 3)
        lo = np.minimum(lo, flat.min(axis=0))
        hi = np.maximum(hi, flat.max(axis=0))
        total += flat.sum(axis=0)
        total_sq += np.square(flat).sum(axis=0)
        n_pixels += flat.shape[0]

    mean = total / n_pixels
    var = np.maximum(total_sq / n_pixels - np.square(mean), 0.0)
    shape = lambda v: v.reshape(3, 1, 1).tolist()
    return {
        "min": shape(lo),
        "max": shape(hi),
        "mean": shape(mean),
        "std": shape(np.sqrt(var)),
        "count": [int(len(idx))],
    }


def build_info(n_episodes: int, total_frames: int, fps: int, n_tasks: int) -> dict:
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

    def video_feature() -> dict:
        return {
            "dtype": "video",
            "shape": [480, 640, 3],
            "names": ["height", "width", "channels"],
            "info": dict(video_info),
        }

    features: Dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [8], "names": ["state"]},
        "action": {"dtype": "float32", "shape": [8], "names": ["actions"]},
        FRONT_KEY: video_feature(),
        WRIST_KEY: video_feature(),
    }
    for key, dtype in [("timestamp", "float32"), ("frame_index", "int64"),
                       ("episode_index", "int64"), ("index", "int64"),
                       ("task_index", "int64")]:
        features[key] = {"dtype": dtype, "shape": [1], "names": None}

    return {
        "codebase_version": "v2.1",
        "robot_type": "franka_fr3",
        "total_episodes": n_episodes,
        "total_frames": total_frames,
        "total_tasks": n_tasks,
        "total_videos": n_episodes * len(IMAGE_KEYS),
        "total_chunks": (n_episodes + CHUNK_SIZE - 1) // CHUNK_SIZE,
        "chunks_size": CHUNK_SIZE,
        "fps": fps,
        "splits": {"train": f"0:{n_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


def main(trajectory_reader=read_trajectory, description: str | None = None) -> None:
    args = parse_args(description=description)
    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    if dst.exists():
        raise FileExistsError(f"Output dir already exists: {dst}. Remove it first.")

    print(f"[simfoundry->v2.1] src={src}")
    print(f"[simfoundry->v2.1] dst={dst}")
    task_desc = repr(args.task) if args.task else "<from hdf5 instruction attr>"
    print(f"[simfoundry->v2.1] fps={args.fps}  task={task_desc}")

    trajectories = collect_all(src)
    if args.limit is not None:
        trajectories = trajectories[: args.limit]
        print(f"[limit] converting first {len(trajectories)} trajectories")
    if not trajectories:
        raise RuntimeError(f"No hdf5 trajectories found under {src}")

    manifest = load_manifest(src)

    (dst / "meta").mkdir(parents=True)
    (dst / "data" / "chunk-000").mkdir(parents=True)

    episodes_meta: List[dict] = []
    episodes_stats: List[dict] = []
    source_rows: List[dict] = []
    task_to_index: Dict[str, int] = {}
    global_index = 0
    total_frames = 0
    state_min = np.full(8, np.inf)
    state_max = np.full(8, -np.inf)
    n_success = 0
    n_zeroed_gripper_actions = 0

    for eidx, (traj_id, n_renders, path) in enumerate(trajectories):
        traj = trajectory_reader(path)
        if args.zero_closed_gripper_threshold is not None:
            action = traj["action"].copy()
            closed = action[:, -1] <= args.zero_closed_gripper_threshold
            n_zeroed_gripper_actions += int(closed.sum())
            action[closed, -1] = 0.0
            traj["action"] = action
        n = traj["length"]
        ep_chunk = eidx // CHUNK_SIZE

        task = args.task or traj["instruction"] or DEFAULT_TASK
        if task not in task_to_index:
            task_to_index[task] = len(task_to_index)
        task_idx = task_to_index[task]

        frame_index = np.arange(n, dtype=np.int64)
        index_col = np.arange(global_index, global_index + n, dtype=np.int64)
        episode_index_col = np.full(n, eidx, dtype=np.int64)
        task_index_col = np.full(n, task_idx, dtype=np.int64)
        timestamp_col = (frame_index / float(args.fps)).astype(np.float32)

        table = pa.table({
            "observation.state": pa.array(traj["state"].tolist(), type=pa.list_(pa.float32())),
            "action": pa.array(traj["action"].tolist(), type=pa.list_(pa.float32())),
            "timestamp": pa.array(timestamp_col.tolist(), type=pa.float32()),
            "frame_index": pa.array(frame_index.tolist(), type=pa.int64()),
            "episode_index": pa.array(episode_index_col.tolist(), type=pa.int64()),
            "index": pa.array(index_col.tolist(), type=pa.int64()),
            "task_index": pa.array(task_index_col.tolist(), type=pa.int64()),
        })
        out_parq = dst / "data" / f"chunk-{ep_chunk:03d}" / f"episode_{eidx:06d}.parquet"
        out_parq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.replace_schema_metadata({}), out_parq)

        for video_key, jpegs in [(FRONT_KEY, traj["head"]), (WRIST_KEY, traj["wrist"])]:
            out_mp4 = dst / "videos" / f"chunk-{ep_chunk:03d}" / video_key / f"episode_{eidx:06d}.mp4"
            encode_jpegs_to_mp4(jpegs, out_mp4, args.fps)

        ep_stats: Dict[str, Any] = {
            "observation.state": feature_stats(traj["state"]),
            "action": feature_stats(traj["action"]),
            FRONT_KEY: image_stats(traj["head"], args.stats_frames),
            WRIST_KEY: image_stats(traj["wrist"], args.stats_frames),
        }
        for key, arr in [("timestamp", timestamp_col), ("frame_index", frame_index),
                         ("episode_index", episode_index_col), ("index", index_col),
                         ("task_index", task_index_col)]:
            ep_stats[key] = scalar_stats(arr)
        episodes_stats.append({"episode_index": eidx, "stats": ep_stats})

        episodes_meta.append({"episode_index": eidx, "tasks": [task], "length": n})

        row = {"episode_index": eidx, "traj_id": traj_id, "n_renders": n_renders,
               "source_file": path.name, "task": task}
        meta = manifest.get(path.name)
        if meta is not None:
            for key in ("attempt", "env", "layout_id", "src_demo", "obj_pos", "ik_fails"):
                if key in meta:
                    row[key] = meta[key]
        row["success"] = bool(traj["reward"].max() > 0)
        source_rows.append(row)

        state_min = np.minimum(state_min, traj["state"].min(axis=0))
        state_max = np.maximum(state_max, traj["state"].max(axis=0))
        n_success += int(row["success"])
        total_frames += n
        global_index += n
        print(f"  episode {eidx:3d} <- {traj_id:24s} {n:4d} frames")

    tasks_sorted = sorted(task_to_index.items(), key=lambda kv: kv[1])
    write_jsonl(dst / "meta" / "tasks.jsonl",
                [{"task_index": i, "task": t} for t, i in tasks_sorted])
    write_jsonl(dst / "meta" / "episodes.jsonl", episodes_meta)
    write_jsonl(dst / "meta" / "episodes_stats.jsonl", episodes_stats)
    write_jsonl(dst / "simfoundry_source.jsonl", source_rows)

    info = build_info(len(episodes_meta), total_frames, args.fps, len(task_to_index))
    (dst / "meta" / "info.json").write_text(json.dumps(info, indent=4))

    n_parq = len(list((dst / "data").rglob("*.parquet")))
    n_mp4 = len(list((dst / "videos").rglob("*.mp4")))
    print(f"\n[simfoundry->v2.1] DONE: {len(episodes_meta)} episodes, {total_frames} frames")
    print(f"  output:  {dst}")
    print(f"  parquet: {n_parq}")
    print(f"  videos:  {n_mp4} (expect {len(episodes_meta) * len(IMAGE_KEYS)})")
    print(f"  success: {n_success}/{len(episodes_meta)}")
    print(f"  tasks:   {len(task_to_index)} -> {[t for t, _ in tasks_sorted]}")
    if args.zero_closed_gripper_threshold is not None:
        print(f"  zeroed gripper actions: {n_zeroed_gripper_actions} "
              f"(threshold <= {args.zero_closed_gripper_threshold:g})")
    print(f"  state[0:7] joint range: [{state_min[:7].min():.3f}, {state_max[:7].max():.3f}]")
    print(f"  state[7]  gripper range: [{state_min[7]:.4f}, {state_max[7]:.4f}]")
    print("\n  Next steps:")
    print(f"    1. verify gripper scale against mix3 (open=0.9444, closed=0.459/0.015/0.058)")
    print(f"    2. precompute text embeds for any task string not already cached:")
    for t, _ in tasks_sorted:
        print(f"       {t!r}")
    print(f"    3. point a configs/data/*.yaml dataset_dirs entry at {dst}")


if __name__ == "__main__":
    main()
