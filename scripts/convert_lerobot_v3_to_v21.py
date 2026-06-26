"""
Convert a LeRobot v3.0 dataset directory to v2.1 layout in-place (or to OUT_DIR).

v3 layout (input):
  meta/info.json                        codebase_version=v3.0, data_path/video_path = chunk file template
  meta/tasks.parquet  (or tasks.jsonl)
  meta/episodes/chunk-XXX/file-YYY.parquet   one row per episode with timestamps/stats
  data/chunk-XXX/file-YYY.parquet            big parquet with all frames
  videos/{video_key}/chunk-XXX/file-YYY.mp4  concatenated videos

v2.1 layout (output):
  meta/info.json                        codebase_version=v2.1
  meta/tasks.jsonl
  meta/episodes.jsonl                   one line per episode {episode_index, tasks, length}
  meta/episodes_stats.jsonl             one line per episode {episode_index, stats}
  data/chunk-XXX/episode_NNNNNN.parquet one parquet per episode
  videos/chunk-XXX/{video_key}/episode_NNNNNN.mp4

Usage:
  python scripts/convert_lerobot_v3_to_v21.py --src <SRC> [--dst <DST>]

If --dst is omitted, conversion is done into the source directory (overwrites meta/data/videos).
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import pyarrow as pa
import pyarrow.parquet as pq


CHUNK_SIZE = 1000  # episodes per chunk in v2.1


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


def read_tasks(src: Path) -> List[dict]:
    """Return list of {task_index, task}."""
    p_jsonl = src / "meta" / "tasks.jsonl"
    p_parq = src / "meta" / "tasks.parquet"
    if p_jsonl.exists():
        return load_jsonl(p_jsonl)
    if p_parq.exists():
        t = pq.read_table(p_parq).to_pylist()
        return [{"task_index": int(r["task_index"]), "task": r["task"]} for r in t]
    raise FileNotFoundError(f"No tasks file in {src/'meta'}")


def read_v3_info(src: Path) -> dict:
    return json.loads((src / "meta" / "info.json").read_text())


def read_v3_episodes(src: Path) -> List[dict]:
    """Read all per-episode metadata parquets under meta/episodes/, sorted by episode_index."""
    files = sorted((src / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episodes parquet under {src/'meta'/'episodes'}")
    rows: List[dict] = []
    for fp in files:
        rows.extend(pq.read_table(fp).to_pylist())
    rows.sort(key=lambda r: r["episode_index"])
    return rows


def split_data_parquet(
    src: Path, dst: Path, episodes: List[dict], v3_info: dict
) -> None:
    """Read big data parquets, split per-episode, write v2.1 layout."""
    data_template_v3 = v3_info["data_path"]
    # group episodes by source data file (chunk_index, file_index)
    grouped: Dict[tuple, List[dict]] = {}
    for ep in episodes:
        key = (ep["data/chunk_index"], ep["data/file_index"])
        grouped.setdefault(key, []).append(ep)

    for (ch, fi), eps in grouped.items():
        src_parq = src / data_template_v3.format(chunk_index=ch, file_index=fi)
        tbl = pq.read_table(src_parq)
        # use episode_index column to split
        ep_col = tbl.column("episode_index").to_pylist()
        # build mapping ep_idx -> row indices
        idx_map: Dict[int, List[int]] = {}
        for i, e in enumerate(ep_col):
            idx_map.setdefault(int(e), []).append(i)

        for ep in eps:
            eidx = int(ep["episode_index"])
            indices = idx_map.get(eidx, [])
            if not indices:
                raise RuntimeError(f"No rows for episode {eidx} in {src_parq}")
            # contiguous slice (LeRobot data is sorted by episode then frame)
            start, end = indices[0], indices[-1] + 1
            sub = tbl.slice(start, end - start)
            # Strip HuggingFace schema metadata inherited from the v3 parquet, since
            # it uses `_type: "List"` which older `datasets` versions don't recognize.
            sub = sub.replace_schema_metadata({})
            episode_chunk = eidx // CHUNK_SIZE
            out_path = dst / "data" / f"chunk-{episode_chunk:03d}" / f"episode_{eidx:06d}.parquet"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(sub, out_path)
            print(f"  data: episode {eidx} -> {out_path.relative_to(dst)} ({sub.num_rows} rows)")


def split_videos(src: Path, dst: Path, episodes: List[dict], v3_info: dict) -> None:
    """Use ffmpeg to slice big mp4 into per-episode mp4 by from/to timestamps."""
    video_template_v3 = v3_info["video_path"]
    video_keys = [k for k, ft in v3_info["features"].items() if ft["dtype"] == "video"]

    for vk in video_keys:
        for ep in episodes:
            eidx = int(ep["episode_index"])
            ch = ep[f"videos/{vk}/chunk_index"]
            fi = ep[f"videos/{vk}/file_index"]
            t_from = float(ep[f"videos/{vk}/from_timestamp"])
            t_to = float(ep[f"videos/{vk}/to_timestamp"])
            duration = t_to - t_from

            src_mp4 = src / video_template_v3.format(
                video_key=vk, chunk_index=ch, file_index=fi
            )
            episode_chunk = eidx // CHUNK_SIZE
            out_mp4 = (
                dst
                / "videos"
                / f"chunk-{episode_chunk:03d}"
                / vk
                / f"episode_{eidx:06d}.mp4"
            )
            out_mp4.parent.mkdir(parents=True, exist_ok=True)

            # Re-encode (not stream copy) so each output starts at keyframe 0 and the
            # downstream pyav decoder finds frame boundaries cleanly. Use libx264 (widely
            # supported by pyav); keep the original fps. Quality is high (crf=18).
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{t_from:.6f}",
                "-i", str(src_mp4),
                "-t", f"{duration:.6f}",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-preset", "veryfast",
                "-crf", "18",
                "-an",
                str(out_mp4),
            ]
            print(f"  video: ep{eidx} {vk} ({duration:.2f}s) -> {out_mp4.relative_to(dst)}")
            subprocess.run(cmd, check=True)


def build_episodes_jsonl(episodes: List[dict]) -> List[dict]:
    out = []
    for ep in episodes:
        out.append(
            {
                "episode_index": int(ep["episode_index"]),
                "tasks": list(ep["tasks"]),
                "length": int(ep["length"]),
            }
        )
    return out


def build_episodes_stats_jsonl(episodes: List[dict], v3_info: dict) -> List[dict]:
    """Reshape stats/{feature}/{metric} columns into v2.1 stats dict."""
    feature_keys = list(v3_info["features"].keys())
    metrics = ["min", "max", "mean", "std", "count"]
    out = []
    for ep in episodes:
        stats: Dict[str, Dict[str, Any]] = {}
        for fk in feature_keys:
            feat_stats: Dict[str, Any] = {}
            for m in metrics:
                col = f"stats/{fk}/{m}"
                if col in ep:
                    feat_stats[m] = to_python(ep[col])
            if feat_stats:
                stats[fk] = feat_stats
        out.append(
            {"episode_index": int(ep["episode_index"]), "stats": stats}
        )
    return out


def build_v21_info(v3_info: dict, episodes: List[dict]) -> dict:
    total_episodes = len(episodes)
    total_frames = sum(int(ep["length"]) for ep in episodes)
    video_keys = [k for k, ft in v3_info["features"].items() if ft["dtype"] == "video"]
    total_videos = total_episodes * len(video_keys)
    total_chunks = (total_episodes + CHUNK_SIZE - 1) // CHUNK_SIZE

    info = {
        "codebase_version": "v2.1",
        "robot_type": v3_info.get("robot_type"),
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": v3_info.get("total_tasks", 0),
        "total_videos": total_videos,
        "total_chunks": total_chunks,
        "chunks_size": CHUNK_SIZE,
        "fps": v3_info["fps"],
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": v3_info["features"],
    }
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source v3.0 dataset dir")
    ap.add_argument("--dst", default=None, help="Destination dir (default: same as src)")
    ap.add_argument("--skip-videos", action="store_true", help="Skip video re-splitting")
    ap.add_argument("--skip-data", action="store_true", help="Skip data parquet re-splitting")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve() if args.dst else src
    inplace = src == dst

    print(f"[convert] src={src}")
    print(f"[convert] dst={dst}  (in-place={inplace})")

    v3_info = read_v3_info(src)
    if v3_info.get("codebase_version") != "v3.0":
        print(f"[warn] expected codebase_version=v3.0, got {v3_info.get('codebase_version')}")

    tasks = read_tasks(src)
    episodes = read_v3_episodes(src)
    print(f"[convert] tasks={len(tasks)}  episodes={len(episodes)}")

    if not inplace:
        dst.mkdir(parents=True, exist_ok=True)

    # 1) data parquets
    if not args.skip_data:
        print("[convert] splitting data parquet by episode ...")
        split_data_parquet(src, dst, episodes, v3_info)

    # 2) videos
    if not args.skip_videos:
        print("[convert] splitting videos by episode (ffmpeg) ...")
        split_videos(src, dst, episodes, v3_info)

    # 3) meta files
    print("[convert] writing meta/tasks.jsonl ...")
    write_jsonl(dst / "meta" / "tasks.jsonl", tasks)

    print("[convert] writing meta/episodes.jsonl ...")
    write_jsonl(dst / "meta" / "episodes.jsonl", build_episodes_jsonl(episodes))

    print("[convert] writing meta/episodes_stats.jsonl ...")
    write_jsonl(
        dst / "meta" / "episodes_stats.jsonl",
        build_episodes_stats_jsonl(episodes, v3_info),
    )

    # 4) info.json (v2.1)
    info21 = build_v21_info(v3_info, episodes)
    print("[convert] writing meta/info.json (v2.1) ...")
    (dst / "meta").mkdir(parents=True, exist_ok=True)
    (dst / "meta" / "info.json").write_text(json.dumps(info21, indent=4))

    # 5) cleanup v3 leftovers when doing in-place
    if inplace:
        leftovers = [
            src / "meta" / "tasks.parquet",
            src / "meta" / "episodes",
            src / "meta" / "stats.json",
            src / "data" / "chunk-000" / "file-000.parquet",
        ]
        # also remove old v3-style big mp4 files (file-*.mp4) under videos
        for video_dir in (src / "videos").glob("*/chunk-*"):
            for mp4 in video_dir.glob("file-*.mp4"):
                leftovers.append(mp4)
        for p in leftovers:
            if p.exists():
                print(f"[convert] removing v3 leftover: {p.relative_to(src)}")
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()

    print("[convert] DONE")


if __name__ == "__main__":
    main()
