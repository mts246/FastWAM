"""Dump training pipeline's final model input as PNG for visual inspection.

Usage:
  python scripts/dump_train_input.py \
      --config-name train task=so_arm101_robotwin_finetune \
      +dump.out_dir=./debug_train_input +dump.num_samples=8

Saves for each sample:
  sample_{idx:03d}_frame_{t:02d}.png   (every video frame, range mapped from [-1,1] -> [0,255])
  sample_{idx:03d}_grid.png            (all T frames stitched horizontally)
"""
import os
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from PIL import Image


def _denorm_to_uint8(t: torch.Tensor) -> np.ndarray:
    # t: [C, H, W] in [-1, 1]
    arr = ((t.float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
    return arr.permute(1, 2, 0).cpu().numpy()


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    out_dir = Path(cfg.dump.out_dir)
    num_samples = int(cfg.dump.num_samples)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = hydra.utils.instantiate(cfg.data.train)
    print(f"[dump] dataset len = {len(ds)}, will dump {num_samples} samples to {out_dir}")

    n = min(num_samples, len(ds))
    for i in range(n):
        sample = ds[i]
        video = sample["video"]  # [C, T, H, W] in [-1, 1]
        C, T, H, W = video.shape
        frames = []
        for t in range(T):
            img_np = _denorm_to_uint8(video[:, t, :, :])
            Image.fromarray(img_np).save(out_dir / f"sample_{i:03d}_frame_{t:02d}.png")
            frames.append(img_np)
        grid = np.concatenate(frames, axis=1)
        Image.fromarray(grid).save(out_dir / f"sample_{i:03d}_grid.png")
        print(f"[dump] sample {i:03d}: video={tuple(video.shape)} "
              f"min={float(video.min()):.3f} max={float(video.max()):.3f} "
              f"prompt={sample.get('prompt')!r}")
    print(f"[dump] done -> {out_dir}")


if __name__ == "__main__":
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    main()
