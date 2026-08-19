#!/usr/bin/env python
"""Offline sanity-check: run a trained FastWAM checkpoint on dataset samples and
dump (a) a side-by-side [pred | vae_recon | gt] video mp4 and (b) predicted vs GT
action, so you can tell whether a checkpoint reproduces its *training* data.

Mirrors Trainer._eval_single_sample so results match training-time eval.

Usage:
  source /m2v_intern/genghaotian/miniconda3/etc/profile.d/conda.sh && conda activate fastwam
  python scripts/eval_ckpt_on_dataset.py \
      --run-config ./runs/franka/mix3_joint_delta_lr2e-4_bs128_full/config.yaml \
      --checkpoint ./runs/franka/mix3_joint_delta_lr2e-4_bs128_full/checkpoints/weights/step_001500.pt \
      --split train --num-samples 6 --device cuda:0 \
      --out-dir ./eval_dataset_dump
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image

FASTWAM_ROOT = Path(os.environ.get("FASTWAM_ROOT", "/m2v_intern/genghaotian/FastWAM")).resolve()
if str(FASTWAM_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(FASTWAM_ROOT / "src"))

from fastwam.utils import misc  # noqa: E402
from fastwam.utils.video_io import save_mp4  # noqa: E402
from fastwam.utils.video_metrics import (  # noqa: E402
    pil_frames_to_video_tensor,
    video_psnr,
    video_ssim,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-config", required=True)
    p.add_argument("--checkpoint", required=True, help=".pt (full) or adapter dir (LoRA)")
    p.add_argument("--stats", default=None, help="dataset_stats.json (default: alongside run-config)")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--num-samples", type=int, default=6)
    p.add_argument("--num-inference-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default="./eval_dataset_dump")
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--raw-text-mask", action="store_true",
                   help="use raw cache context/mask (mimic server) instead of the "
                        "training transform context[~mask]=0; mask=ones")
    return p.parse_args()


def load_model(cfg, checkpoint, device):
    if "model" in cfg:
        if "load_text_encoder" in cfg.model:
            cfg.model.load_text_encoder = False
        if "skip_dit_load_from_pretrain" in cfg.model:
            cfg.model.skip_dit_load_from_pretrain = True
        if "action_dit_pretrained_path" in cfg.model:
            cfg.model.action_dit_pretrained_path = None

    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=str(device))

    ckpt_path = Path(checkpoint)
    lineage = ckpt_path / "fastwam_lineage.json" if ckpt_path.is_dir() else None
    if ckpt_path.is_dir() and lineage is not None and lineage.exists():
        from peft import PeftModel
        info = json.loads(lineage.read_text())
        base = info.get("base_checkpoint")
        if not base or not Path(base).is_file():
            raise FileNotFoundError(f"LoRA lineage base_checkpoint not found: {base}")
        print(f"[load] LoRA base: {base}")
        model.load_checkpoint(base)
        print(f"[load] LoRA adapter: {ckpt_path}")
        model = PeftModel.from_pretrained(model, str(ckpt_path))
        model = model.merge_and_unload()
    else:
        print(f"[load] full weights: {checkpoint}")
        model.load_checkpoint(str(checkpoint))
    model.eval()
    return model


def denorm_action(processor, raw_action, proprio_full):
    action_meta = processor.shape_meta["action"]
    state_meta = processor.shape_meta["state"]
    ab = raw_action.detach().float()
    ab = ab.unsqueeze(0) if ab.ndim == 2 else ab
    batch = {"action": ab, "state": proprio_full}
    batch = processor.action_state_merger.backward(batch)
    batch = processor.normalizer.backward(batch)
    merged = {
        "action": {m["key"]: batch["action"][m["key"]].squeeze(0) for m in action_meta},
        "state": {m["key"]: batch["state"][m["key"]].squeeze(0) for m in state_meta},
    }
    merged = processor.action_state_merger.forward(merged)
    return merged["action"]


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)

    cfg = OmegaConf.load(args.run_config)
    out_dir = Path(args.out_dir) / Path(args.run_config).resolve().parent.name
    out_dir.mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(str(out_dir))

    stats = args.stats or str(Path(args.run_config).resolve().parent / "dataset_stats.json")
    if not Path(stats).is_file():
        raise FileNotFoundError(f"dataset_stats.json not found: {stats} (pass --stats)")

    split_cfg = cfg.data[args.split]
    split_cfg.pretrained_norm_stats = stats
    print(f"[data] building {args.split} dataset with stats={stats}")
    dataset = instantiate(split_cfg)
    processor = dataset.lerobot_dataset.processor
    print(f"[data] {args.split} size={len(dataset)}")
    text_cache_dir = str(split_cfg.text_embedding_cache_dir)
    context_len = int(split_cfg.context_len)

    model = load_model(cfg, args.checkpoint, device)
    dtype = model.torch_dtype

    rng = np.random.default_rng(args.seed)
    indices = [int(x) for x in rng.integers(0, len(dataset), size=args.num_samples)]
    print(f"[eval] sampling indices: {indices}")

    summary = []
    for i, idx in enumerate(indices):
        sample = dataset[idx]
        video = sample["video"]                                   # [3,T,H,W] in [-1,1]
        input_image = video[:, 0].unsqueeze(0).to(device, dtype)  # [1,3,H,W]
        num_frames = int(video.shape[1])
        action_gt = sample["action"]                              # [Ta,16] norm+merged
        action_horizon = int(action_gt.shape[0])
        proprio_vec = sample["proprio"][0].to(device, dtype)      # first-frame state [16]
        context = sample["context"].to(device, dtype)             # [L,D]
        context_mask = sample["context_mask"].to(device)          # [L]

        if args.raw_text_mask:
            import hashlib
            hashed = hashlib.sha256(sample["prompt"].encode("utf-8")).hexdigest()
            cpath = Path(text_cache_dir) / f"{hashed}.t5_len{context_len}.wan22ti2v5b.pt"
            pl = torch.load(cpath, map_location="cpu")
            context = pl["context"].to(device, dtype)
            context_mask = pl["mask"].bool().to(device)

        pred = model.infer(
            prompt=None,
            input_image=input_image,
            num_frames=num_frames,
            action=action_gt.to(device, dtype),
            action_horizon=action_horizon,
            proprio=proprio_vec,
            context=context,
            context_mask=context_mask,
            text_cfg_scale=1.0,
            action_cfg_scale=1.0,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed,
            tiled=False,
            test_action_with_infer_action=False,
        )
        pred_video = pred["video"]
        pred_action = pred.get("action", None)

        pred_t = pil_frames_to_video_tensor(pred_video)
        gt_t = ((video.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()

        psnr = ssim = None
        panels = []
        if pred_t.shape == gt_t.shape:
            psnr = video_psnr(pred=pred_t, target=gt_t)
            ssim = video_ssim(pred=pred_t, target=gt_t)
            panels.append(pred_t)
        else:
            print(f"[warn] pred/gt shape mismatch pred={tuple(pred_t.shape)} gt={tuple(gt_t.shape)}; "
                  "saving pred separately")
            sep = []
            for t in range(pred_t.shape[1]):
                fr = (pred_t[:, t].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
                sep.append(Image.fromarray(fr))
            save_mp4(sep, str(out_dir / f"sample_{i:02d}_idx{idx}_PRED.mp4"), fps=args.fps)

        try:
            gt_batch = video.unsqueeze(0).to(device, dtype)
            vae_lat = model._encode_video_latents(gt_batch, tiled=False)
            vae_t = pil_frames_to_video_tensor(model._decode_latents(vae_lat, tiled=False))
            if vae_t.shape == gt_t.shape:
                panels.append(vae_t)
        except Exception as error:  # noqa: BLE001
            print(f"[warn] VAE recon failed: {error}")

        panels.append(gt_t)

        stitched = torch.cat(panels, dim=2).contiguous()
        frames = []
        for t in range(stitched.shape[1]):
            fr = (stitched[:, t].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
            frames.append(Image.fromarray(fr))
        tag = f"psnr{psnr:.1f}" if psnr is not None else "shapemismatch"
        mp4 = out_dir / f"sample_{i:02d}_idx{idx}_{tag}.mp4"
        save_mp4(frames, str(mp4), fps=args.fps)

        first = (input_image[0].detach().float().cpu().clamp(-1, 1) + 1) * 0.5
        Image.fromarray((first.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(
            out_dir / f"sample_{i:02d}_idx{idx}_input.png"
        )

        a_l1 = a_l2 = None
        if pred_action is not None:
            try:
                proprio_full = sample["proprio"].unsqueeze(0).float()
                pred_dn = denorm_action(processor, pred_action, proprio_full)
                gt_dn = denorm_action(processor, action_gt, proprio_full)
                diff = pred_dn - gt_dn
                a_l1 = float(diff.abs().mean())
                a_l2 = float(diff.pow(2).mean())
                np.savez(
                    out_dir / f"sample_{i:02d}_idx{idx}_action.npz",
                    pred=pred_dn.numpy(), gt=gt_dn.numpy(),
                )
            except Exception as error:  # noqa: BLE001
                print(f"[warn] action denorm failed: {error}")

        prompt = sample.get("prompt", "")
        print(f"[{i}] idx={idx} psnr={psnr} ssim={ssim} action_l1={a_l1} "
              f"prompt={prompt!r} -> {mp4.name}")
        summary.append({
            "idx": idx, "psnr": psnr, "ssim": ssim,
            "action_l1": a_l1, "action_l2": a_l2, "prompt": prompt, "video": mp4.name,
        })

    def _mean(key):
        vals = [s[key] for s in summary if s[key] is not None]
        return float(np.mean(vals)) if vals else None

    means = {k: _mean(k) for k in ("psnr", "ssim", "action_l1", "action_l2")}
    (out_dir / "summary.json").write_text(
        json.dumps({"checkpoint": args.checkpoint, "split": args.split,
                    "means": means, "samples": summary}, indent=2)
    )
    print(f"\n[done] mean psnr={means['psnr']} ssim={means['ssim']} "
          f"action_l1={means['action_l1']}")
    print(f"[done] outputs -> {out_dir}")


if __name__ == "__main__":
    main()
