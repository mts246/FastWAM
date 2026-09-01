#!/usr/bin/env python3
"""Build a LeRobot v2.1 dataset containing only a periodic head-slice of the
episodes of a source dataset, without duplicating the video files.

Motivating case: the preprocessed RoboTwin 2.0 release lays out 50 tasks x
(50 clean + 500 augmented) episodes in order, so the "clean" subset is exactly
`episode_index % 550 < 50` (2500 of 27500 episodes).

What the output contains:
  meta/info.json            totals/splits rewritten for the subset
  meta/tasks.jsonl          symlink to the source file (task_index space is kept
                            intact, so parquet task_index columns and any cached
                            text embeddings stay valid)
  meta/episodes.jsonl       renumbered 0..N-1, original tasks/length preserved
  meta/episodes_stats.jsonl original per-feature stats, with the episode_index
                            and index scalar stats corrected for renumbering
  data/chunk-XXX/*.parquet  rewritten: episode_index renumbered, index made
                            globally contiguous; all other columns copied as-is
  videos/chunk-XXX/<key>/*.mp4  absolute symlinks to the source videos

Usage:
  python scripts/make_lerobot_episode_subset.py \
      --src ./data/robotwin2.0/robotwin2.0 \
      --dst ./data/lerobot_robotwin2.0_clean \
      --period 550 --keep-head 50

  # inspect the selection without writing anything
  python scripts/make_lerobot_episode_subset.py --src ... --dst ... \
      --period 550 --keep-head 50 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pyarrow as pa
import pyarrow.parquet as pq

CHUNK_SIZE_FALLBACK = 1000


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Source LeRobot v2.1 dataset root")
    ap.add_argument("--dst", required=True, help="Destination dataset root")
    ap.add_argument("--period", type=int, required=True,
                    help="Group size in episodes (e.g. 550 = 50 clean + 500 augmented)")
    ap.add_argument("--keep-head", type=int, required=True,
                    help="How many episodes to keep at the head of each group (e.g. 50)")
    ap.add_argument("--copy-videos", action="store_true",
                    help="Copy mp4 files instead of symlinking them")
    ap.add_argument("--dry-run", action="store_true", help="Report the selection and exit")
    return ap.parse_args()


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


def scalar_stats(values: List[int]) -> dict:
    lo = float(min(values))
    hi = float(max(values))
    mean = sum(float(v) for v in values) / len(values)
    var = sum((float(v) - mean) ** 2 for v in values) / len(values)
    return {"min": [lo], "max": [hi], "mean": [mean], "std": [var ** 0.5],
            "count": [len(values)]}


def video_keys(info: dict) -> List[str]:
    return [k for k, v in info.get("features", {}).items() if v.get("dtype") == "video"]


def main() -> None:
    args = parse_args()
    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()

    if args.keep_head <= 0 or args.period <= 0 or args.keep_head > args.period:
        raise ValueError(f"need 0 < keep_head <= period, got {args.keep_head} / {args.period}")

    info = json.loads((src / "meta" / "info.json").read_text())
    src_chunk_size = int(info.get("chunks_size", CHUNK_SIZE_FALLBACK))
    episodes_meta = {int(r["episode_index"]): r for r in load_jsonl(src / "meta" / "episodes.jsonl")}
    stats_by_ep = {int(r["episode_index"]): r for r in load_jsonl(src / "meta" / "episodes_stats.jsonl")}
    keys = video_keys(info)

    selected = sorted(e for e in episodes_meta if (e % args.period) < args.keep_head)
    total_frames = sum(int(episodes_meta[e].get("length", 0)) for e in selected)

    print(f"[subset] src={src}")
    print(f"[subset] dst={dst}")
    print(f"[subset] rule: episode_index % {args.period} < {args.keep_head}")
    print(f"[subset] episodes {len(selected)}/{len(episodes_meta)} "
          f"({100.0 * len(selected) / max(len(episodes_meta), 1):.1f}%), frames {total_frames}")
    print(f"[subset] video keys: {keys}")
    print(f"[subset] videos: {'copy' if args.copy_videos else 'symlink'}")
    if selected[:3]:
        print(f"[subset] first selected: {selected[:5]} ... last: {selected[-3:]}")

    if args.dry_run:
        print("[subset] dry-run, nothing written")
        return
    if dst.exists():
        raise FileExistsError(f"Output dir already exists: {dst}. Remove it first.")

    (dst / "meta").mkdir(parents=True)

    src_tasks = src / "meta" / "tasks.jsonl"
    os.symlink(src_tasks, dst / "meta" / "tasks.jsonl")

    new_episodes: List[dict] = []
    new_stats: List[dict] = []
    global_index = 0

    for new_idx, old_idx in enumerate(selected):
        old_chunk = old_idx // src_chunk_size
        new_chunk = new_idx // src_chunk_size

        src_parq = src / "data" / f"chunk-{old_chunk:03d}" / f"episode_{old_idx:06d}.parquet"
        table = pq.read_table(src_parq)
        n = table.num_rows

        index_values = list(range(global_index, global_index + n))
        table = table.set_column(
            table.column_names.index("episode_index"), "episode_index",
            pa.array([new_idx] * n, type=pa.int64()))
        table = table.set_column(
            table.column_names.index("index"), "index",
            pa.array(index_values, type=pa.int64()))

        dst_parq = dst / "data" / f"chunk-{new_chunk:03d}" / f"episode_{new_idx:06d}.parquet"
        dst_parq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.replace_schema_metadata({}), dst_parq)

        for key in keys:
            src_mp4 = src / "videos" / f"chunk-{old_chunk:03d}" / key / f"episode_{old_idx:06d}.mp4"
            dst_mp4 = dst / "videos" / f"chunk-{new_chunk:03d}" / key / f"episode_{new_idx:06d}.mp4"
            dst_mp4.parent.mkdir(parents=True, exist_ok=True)
            if not src_mp4.is_file():
                raise FileNotFoundError(f"missing source video: {src_mp4}")
            if args.copy_videos:
                import shutil
                shutil.copy2(src_mp4, dst_mp4)
            else:
                os.symlink(src_mp4, dst_mp4)

        src_ep = episodes_meta[old_idx]
        new_episodes.append({"episode_index": new_idx,
                             "tasks": src_ep.get("tasks", []),
                             "length": int(src_ep.get("length", n))})

        old_stat = stats_by_ep.get(old_idx)
        if old_stat is not None:
            stats: Dict[str, Any] = dict(old_stat["stats"])
            if "episode_index" in stats:
                stats["episode_index"] = scalar_stats([new_idx] * n)
            if "index" in stats:
                stats["index"] = scalar_stats(index_values)
            new_stats.append({"episode_index": new_idx, "stats": stats})

        global_index += n
        if new_idx % 250 == 0 or new_idx == len(selected) - 1:
            print(f"  [{new_idx + 1}/{len(selected)}] old_ep={old_idx} frames={n}")

    write_jsonl(dst / "meta" / "episodes.jsonl", new_episodes)
    write_jsonl(dst / "meta" / "episodes_stats.jsonl", new_stats)

    n_ep = len(new_episodes)
    new_info = dict(info)
    new_info["total_episodes"] = n_ep
    new_info["total_frames"] = global_index
    new_info["total_videos"] = n_ep * len(keys)
    new_info["total_chunks"] = (n_ep + src_chunk_size - 1) // src_chunk_size
    new_info["splits"] = {"train": f"0:{n_ep}"}
    (dst / "meta" / "info.json").write_text(json.dumps(new_info, indent=4))

    (dst / "subset_source.json").write_text(json.dumps({
        "source": str(src),
        "rule": f"episode_index % {args.period} < {args.keep_head}",
        "period": args.period,
        "keep_head": args.keep_head,
        "num_episodes": n_ep,
        "num_frames": global_index,
        "videos": "copied" if args.copy_videos else "symlinked",
        "source_episode_indices": selected,
    }, indent=2))

    n_parq = len(list((dst / "data").rglob("*.parquet")))
    n_mp4 = len(list((dst / "videos").rglob("*.mp4")))
    print(f"\n[subset] DONE: {n_ep} episodes, {global_index} frames")
    print(f"  output:  {dst}")
    print(f"  parquet: {n_parq}")
    print(f"  videos:  {n_mp4} (expect {n_ep * len(keys)})")
    print(f"  tasks.jsonl symlinked -> {src_tasks}")
    print(f"  mapping saved to {dst / 'subset_source.json'}")


if __name__ == "__main__":
    main()
