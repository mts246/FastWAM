import logging
import json
import inspect
import os
import re
from math import ceil
from pathlib import Path
import time

import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .utils.fs import ensure_dir
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim
from .peft_utils import (
    configure_finetuning,
    apply_finetune_train_mode,
    is_peft_model,
    unwrap_fastwam_model,
    trainable_parameter_summary,
)

logger = get_logger(__name__)


class Wan22Trainer:
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.save_state_every = int(cfg.get("save_state_every", self.save_every))
        self.save_latest_state_every = int(cfg.get("save_latest_state_every", 0))
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.eval_num_samples = int(cfg.get("eval_num_samples", 1))
        # When True, every eval call sees the same samples, the same diffusion
        # timesteps and the same noise, so eval curves reflect only weight changes.
        self.eval_deterministic = bool(cfg.get("eval_deterministic", True))
        self.eval_seed = int(cfg.get("eval_seed", 12345))
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)
        
        self.resume = cfg.resume
        # finetune config: 支持 full / lora / frozen 三种 dit_mode。
        # 不配 finetune 块时默认 full（等价旧行为），保持向后兼容。
        self.finetune_cfg = cfg.get("finetune")
        if self.finetune_cfg is None:
            self.finetune_cfg = OmegaConf.create({
                "stage": "joint",
                "dit_mode": "full",
                "train_action_encoder": True,
                "train_action_head": True,
                "train_proprio_encoder": True,
                "loss": {"lambda_video": 1.0, "lambda_action": 1.0},
                "lora": None,
            })
        # Warmup mode: freeze video/action DiT backbone, only train the input/output
        # projection layers tied to the (new) action space:
        #   proprio_encoder + action_expert.action_encoder + action_expert.head
        # Defaults to False -> behaviour identical to the previous framework.
        self.warmup_proj_only = bool(cfg.get("warmup_proj_only", False))
        # reset_proj_layers: True 时在 resume 加载完 ckpt 后，把与 action space 相关的
        # 三个投影层（action_encoder + head + proprio_encoder）重新随机初始化，
        # 便于在新 action space 上从头 warmup。默认 False，行为与旧框架一致。
        self.reset_proj_layers = bool(cfg.get("reset_proj_layers", False))
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )
        
        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            self.accelerator.state.deepspeed_plugin.deepspeed_config.get("zero_optimization", {}).get("stage", "unknown"),
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")
        #import ipdb
        #ipdb.set_trace()
        # Freeze non-trainable modules before optimizer/deepspeed initialization.
        # This keeps DiT (+ optional proprio encoder) as trainable when ZeRO builds optimizer state.
        self._apply_train_mode(self.model)
        # Load .pt weight-only checkpoint BEFORE optimizer/ZeRO init, so optimizer
        # state is built against the resumed weights (matches tujiahang's flow).
        self._load_weight_init_before_prepare()
        # PEFT wrap (LoRA) MUST happen after weight load and BEFORE optimizer/ZeRO init:
        # - after load: checkpoint keys map to base_layer correctly
        # - before optimizer: LoRA adapter params are included in trainable set
        self.model = configure_finetuning(self.model, self.finetune_cfg)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("Finetune configuration produced no trainable parameters.")
        _ps = trainable_parameter_summary(self.model)
        logger.info(
            "Finetune topology: stage=%s dit_mode=%s trainable=%d total=%d ratio=%.6f",
            self.finetune_cfg.get("stage", "joint"),
            self.finetune_cfg.get("dit_mode", "full"),
            int(_ps["trainable_params"]),
            int(_ps["total_params"]),
            float(_ps["trainable_ratio"]),
        )
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )
        
        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        warmup_steps = int(total_train_steps * 0.05)
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        self.adapters_dir = os.path.join(self.checkpoint_root, "adapters")
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.adapters_dir)
        ensure_dir(self.eval_dir)

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        # NOTE: weight-only .pt loading moved to _load_weight_init_before_prepare()
        # (before optimizer/ZeRO init). Only full-state directory resume remains here.
        self._resume_training_state_after_prepare()

        val_size = len(self.val_dataset) if self.val_dataset is not None else len(self.train_dataset)
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)
        logger.info(
            "Eval protocol: num_samples=%d deterministic=%s seed=%d "
            "(deterministic pins the eval samples, diffusion timesteps and noise)",
            self.eval_num_samples, self.eval_deterministic, self.eval_seed,
        )

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        wandb_id = self.cfg.wandb.get("id", None) if hasattr(self.cfg.wandb, "get") else getattr(self.cfg.wandb, "id", None)
        wandb_resume = self.cfg.wandb.get("resume", None) if hasattr(self.cfg.wandb, "get") else getattr(self.cfg.wandb, "resume", None)
        wandb_id = None if wandb_id in (None, "null", "") else str(wandb_id)
        wandb_resume = None if wandb_resume in (None, "null", "") else str(wandb_resume)

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
            id=wandb_id,
            resume=wandb_resume,
        )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s id=%s resume=%s",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            self.cfg.wandb.name,
            wandb_id,
            wandb_resume,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log(payload, step=self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=self.learning_rate * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )
    
    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _load_weight_init_before_prepare(self):
        """Load .pt weight-only checkpoint BEFORE accelerator.prepare() / optimizer init,
        so ZeRO optimizer state is built against the resumed weights. Only .pt files are
        handled here; full-state directory resume is deferred to _resume_training_state_after_prepare().
        """
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            # Directory resume handled after prepare().
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        # LoRA joint stage: base weights must fully match (strict=True) so the adapter
        # trains on top of a complete base. skip_prefixes allow heterogeneous transfer.
        weight_init_skip_prefixes = tuple(self.cfg.get("weight_init_skip_prefixes", []) or [])
        strict = bool(self.finetune_cfg.get("dit_mode") == "lora"
                      and self.finetune_cfg.get("stage") == "joint"
                      and not weight_init_skip_prefixes)
        logger.info("Loading weight checkpoint before prepare: %s (strict=%s)", resume, strict)
        self.model.load_checkpoint(
            str(resume_path),
            optimizer=None,
            skip_prefixes=weight_init_skip_prefixes,
            strict=strict,
        )
        logger.warning("Loaded .pt weights before prepare; optimizer/scheduler/step start from zero.")
        self._maybe_reset_proj_layers()

    def _resume_training_state_after_prepare(self):
        """Resume full training state (optimizer/scheduler/dataloader progress) from a
        state directory after accelerator.prepare(). Weight-only .pt resume was already
        handled in _load_weight_init_before_prepare().
        """
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if not resume_path.is_dir():
            # .pt case already handled before prepare().
            return
        logger.info("Resuming full training state from directory: %s", resume)
        self.load_training_state(str(resume_path))

    # Legacy entry point kept for reference; superseded by the two methods above.
    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        logger.info("Loading weight checkpoint only: %s", resume)
        self.accelerator.unwrap_model(self.model).load_checkpoint(str(resume_path), optimizer=None)
        logger.warning("Loaded .pt weights only; optimizer/scheduler/step were not restored under ZeRO2.")
        self._maybe_reset_proj_layers()

    def _maybe_reset_proj_layers(self):
        if not self.reset_proj_layers:
            return
        if not self.warmup_proj_only:
            logger.warning(
                "reset_proj_layers=True is ignored because warmup_proj_only=False; "
                "projection layers are only reset in warmup mode."
            )
            return
        model = self.accelerator.unwrap_model(self.model)
        if not hasattr(model, "reset_action_space_proj_layers"):
            raise AttributeError(
                "reset_proj_layers=True but model lacks `reset_action_space_proj_layers`."
            )
        model.reset_action_space_proj_layers()

    def _set_dit_only_train_mode(self):
        # Match DiffSynth's freeze_except("dit"): only DiT stays trainable/in-train-mode.
        # In warmup_proj_only mode, only the action-space projection layers are trained.
        # With finetune block, apply_finetune_train_mode handles full/lora/frozen modes.
        model = self.accelerator.unwrap_model(self.model)
        if self.warmup_proj_only:
            self._apply_train_mode(model)
        else:
            apply_finetune_train_mode(model, self.finetune_cfg)

    def _apply_train_mode(self, model):
        if self.warmup_proj_only:
            logger.info(
                "Warmup mode: freezing video/action DiT backbone; training only "
                "proprio_encoder + action_encoder + action head."
            )
            self._apply_proj_only_train_mode(model)
        else:
            logger.info("Setting DiT to train mode and freezing other model components.")
            self._apply_dit_only_train_mode(model)

    def _collect_trainable_params(self, model):
        if self.warmup_proj_only:
            return self._proj_only_params(model)
        trainable_params = list(model.dit.parameters())
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            trainable_params.extend(list(proprio_encoder.parameters()))
        return trainable_params

    @staticmethod
    def _proj_only_modules(model):
        """Return the action-space projection modules to train during warmup:
        proprio_encoder, action_expert.action_encoder, action_expert.head.
        """
        modules = []
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            modules.append(proprio_encoder)
        action_expert = getattr(model, "action_expert", None)
        if action_expert is None:
            raise AttributeError(
                "warmup_proj_only requires `model.action_expert`; not found on this model."
            )
        modules.append(action_expert.action_encoder)
        modules.append(action_expert.head)
        return modules

    @classmethod
    def _proj_only_params(cls, model):
        params = []
        for m in cls._proj_only_modules(model):
            params.extend(list(m.parameters()))
        return params

    @classmethod
    def _apply_proj_only_train_mode(cls, model):
        model.eval()
        model.requires_grad_(False)
        for m in cls._proj_only_modules(model):
            m.train()
            m.requires_grad_(True)

    @staticmethod
    def _apply_dit_only_train_mode(model):
        model.eval()
        model.requires_grad_(False)
        model.dit.train()
        model.dit.requires_grad_(True)
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            proprio_encoder.train()
            proprio_encoder.requires_grad_(True)

    @staticmethod
    def _to_batched_eval_sample(sample):
        video = sample["video"]
        prompt = sample["prompt"]
        action = sample.get("action", None)
        proprio = sample.get("proprio", None)
        context = sample.get("context", None)
        context_mask = sample.get("context_mask", None)

        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Expected tensor video for evaluation, got {type(video)}. "
                "Evaluation now expects `video` with shape [3,T,H,W] or [B,3,T,H,W]."
            )
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(f"Expected video shape [3,T,H,W] or [B,3,T,H,W], got {tuple(video.shape)}")
        num_video_frames = video.shape[2]
        if num_video_frames <= 1:
            raise ValueError(f"`sample['video']` must have at least 2 frames for action evaluation, got {num_video_frames}")

        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)
        elif not isinstance(prompt, list):
            raise TypeError(f"Expected prompt type str/list[str], got {type(prompt)}")
        if len(prompt) != video.shape[0]:
            raise ValueError(f"Prompt batch mismatch: len(prompt)={len(prompt)} vs video batch={video.shape[0]}")
        
        action_horizon = None
        action = None
        if "action" in sample:
            action = sample["action"]
            if not isinstance(action, torch.Tensor):
                raise TypeError(
                    f"`sample['action']` must be a torch.Tensor, got {type(action)}"
                )
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3:
                raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
            if action.shape[1] % (num_video_frames - 1) != 0:
                raise ValueError(f"`sample['action']` temporal dimension must be divisible by video frames-1={num_video_frames - 1}, got {action.shape[1]}")
            action_horizon = int(action.shape[1])

        proprio = None
        if "proprio" in sample:
            proprio = sample["proprio"]
            if not isinstance(proprio, torch.Tensor):
                raise TypeError(f"`sample['proprio']` must be a torch.Tensor, got {type(proprio)}")
            if proprio.ndim == 2:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must both exist in eval sample.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )

        return {
            "video": video,
            "prompt": prompt,
            "action": action,
            "proprio": proprio,
            "context": context,
            "context_mask": context_mask,
            "action_horizon": action_horizon,
        }

    @torch.no_grad()
    def _eval_single_sample(self, sample, save_video: bool = False) -> tuple[torch.Tensor, str | None]:
        """Run eval (loss + rollout + VAE recon) on one sample; return metrics tensor
        and optionally the stitched video path. Metrics order matches the gather layout:
        [val_loss, psnr_rg, ssim_rg, psnr_rd, ssim_rd, psnr_dg, ssim_dg, action_l2, action_l1]."""
        model = self.accelerator.unwrap_model(self.model)

        # 1. training loss
        with self.accelerator.autocast():
            val_loss, val_loss_dict = model.training_loss(sample)
            val_loss = val_loss.float().item()
        # Already lambda-weighted by training_loss, so the parts sum to val_loss.
        # -1.0 marks "not produced by this model" (e.g. video-only Wan22 has no action term).
        val_loss_video = float(val_loss_dict.get("loss_video", -1.0))
        val_loss_action = float(val_loss_dict.get("loss_action", -1.0))

        prompt = sample["prompt"][0]
        video0 = sample["video"][0]
        action = sample["action"][0] if "action" in sample and sample["action"] is not None else None
        proprio = sample["proprio"][0, 0] if "proprio" in sample and sample["proprio"] is not None else None
        input_image = video0[:, 0].unsqueeze(0)
        _, num_frames, _, _ = video0.shape

        # 2. inference and video saving
        infer_kwargs = {
            "input_image": input_image,
            "num_frames": num_frames,
            "action": action,
            "action_horizon": sample['action_horizon'],
            "proprio": proprio,
            "text_cfg_scale": 1.0,
            "action_cfg_scale": 1.0,
            "num_inference_steps": self.eval_num_inference_steps,
            "seed": 42,
            "tiled": False,
            "test_action_with_infer_action": False,
        }
        if sample["context"] is not None:
            infer_kwargs["prompt"] = None
            infer_kwargs["context"] = sample["context"][0]
            infer_kwargs["context_mask"] = sample["context_mask"][0]
        else:
            infer_kwargs["prompt"] = prompt

        pred = model.infer(**infer_kwargs)

        pred_video = pred["video"]
        pred_action = pred.get("action", None)

        # 3. inference metrics against GT video
        pred_video_tensor = pil_frames_to_video_tensor(pred_video)
        gt_video_tensor = ((video0.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()

        assert pred_video_tensor.shape == gt_video_tensor.shape, (
            "Eval infer prediction/GT shape mismatch: "
            f"pred={tuple(pred_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_rollout_vs_gt = video_psnr(pred=pred_video_tensor, target=gt_video_tensor)
        ssim_rollout_vs_gt = video_ssim(pred=pred_video_tensor, target=gt_video_tensor)

        action_l1 = None
        action_l2 = None
        if action is not None and pred_action is not None:
            if sample["proprio"] is None:
                raise ValueError("Eval sample must contain `proprio` for action denormalization.")
            proprio_full = sample["proprio"].detach().to(device="cpu", dtype=torch.float32)

            processor = self.val_dataset.lerobot_dataset.processor

            denorm_actions = {}
            action_meta = processor.shape_meta["action"]
            state_meta = processor.shape_meta["state"]
            for action_name, raw_action in (("pred", pred_action), ("gt", action)):
                if not isinstance(raw_action, torch.Tensor):
                    raise TypeError(f"{action_name} action must be a torch.Tensor, got {type(raw_action)}")
                if raw_action.ndim == 2:
                    action_btd = raw_action.unsqueeze(0)
                elif raw_action.ndim == 3 and raw_action.shape[0] == 1:
                    action_btd = raw_action
                else:
                    raise ValueError(
                        f"{action_name} action must have shape [T, D] or [1, T, D], got {tuple(raw_action.shape)}"
                    )
                action_btd = action_btd.detach().to(device="cpu", dtype=torch.float32)

                batch = {
                    "action": action_btd,
                    "state": proprio_full,
                }
                batch = processor.action_state_merger.backward(batch)
                batch = processor.normalizer.backward(batch)
                merged_batch = {
                    "action": {meta["key"]: batch["action"][meta["key"]].squeeze(0) for meta in action_meta},
                    "state": {meta["key"]: batch["state"][meta["key"]].squeeze(0) for meta in state_meta},
                }
                merged_batch = processor.action_state_merger.forward(merged_batch)
                denorm_action = merged_batch["action"].unsqueeze(0)
                if denorm_action.ndim != 3 or denorm_action.shape[0] != 1:
                    raise ValueError(
                        f"Denormalized {action_name} action must have shape [1, T, D], got {tuple(denorm_action.shape)}"
                    )
                denorm_actions[action_name] = denorm_action

            pred_action_denorm = denorm_actions["pred"]
            gt_action_denorm = denorm_actions["gt"]

            if pred_action_denorm.shape != gt_action_denorm.shape:
                raise ValueError(
                    "Predicted action/GT action shape mismatch after denormalization: "
                    f"pred={tuple(pred_action_denorm.shape)} vs gt={tuple(gt_action_denorm.shape)}"
                )
            action_diff = pred_action_denorm - gt_action_denorm
            action_l1 = action_diff.abs().mean().item()
            action_l2 = action_diff.pow(2).mean().item()

        # 4. VAE reconstruction metrics against GT video
        gt_video_batch = video0.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
        vae_latents = model._encode_video_latents(gt_video_batch, tiled=False)
        vae_recon_video = model._decode_latents(vae_latents, tiled=False)
        vae_video_tensor = pil_frames_to_video_tensor(vae_recon_video)

        assert vae_video_tensor.shape == gt_video_tensor.shape, (
            "Eval VAE reconstruction/GT shape mismatch: "
            f"vae={tuple(vae_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_decode_vs_gt = video_psnr(pred=vae_video_tensor, target=gt_video_tensor)
        ssim_decode_vs_gt = video_ssim(pred=vae_video_tensor, target=gt_video_tensor)

        psnr_rollout_vs_decode = video_psnr(pred=pred_video_tensor, target=vae_video_tensor)
        ssim_rollout_vs_decode = video_ssim(pred=pred_video_tensor, target=vae_video_tensor)

        video_path = None
        if save_video:
            stitched_video_tensor = torch.cat(
                [pred_video_tensor, vae_video_tensor, gt_video_tensor],
                dim=2,
            ).contiguous()
            stitched_frames = []
            for t in range(stitched_video_tensor.shape[1]):
                frame = (stitched_video_tensor[:, t].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
                stitched_frames.append(Image.fromarray(frame))

            video_path = os.path.join(
                self.eval_dir,
                f"step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}.mp4",
            )
            save_mp4(stitched_frames, video_path, fps=8)

        local_metrics = torch.tensor(
            [
                float(val_loss),
                float(psnr_rollout_vs_gt),
                float(ssim_rollout_vs_gt),
                float(psnr_rollout_vs_decode),
                float(ssim_rollout_vs_decode),
                float(psnr_decode_vs_gt),
                float(ssim_decode_vs_gt),
                float(action_l2) if action_l2 is not None else -1.0,
                float(action_l1) if action_l1 is not None else -1.0,
                val_loss_video,
                val_loss_action,
            ],
            device=self.accelerator.device,
            dtype=torch.float32,
        )
        return local_metrics, video_path, (action_l1 is not None)

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        model = self.accelerator.unwrap_model(self.model)
        was_dit_training = model.dit.training
        model.eval()

        n_samples = max(int(self.eval_num_samples), 1)
        # Sample choice. Dropping global_step from the seed pins the eval set for the
        # whole run; process_index is kept so ranks still cover different samples.
        if self.eval_deterministic:
            sample_seed = self.eval_seed + self.accelerator.process_index
        else:
            sample_seed = self.global_step + self.accelerator.process_index
        rng = torch.Generator(device="cpu").manual_seed(sample_seed)
        eval_indices = torch.randint(0, len(self.val_dataset), (n_samples,), generator=rng).tolist()

        # Diffusion timestep (scheduler_continuous.sample_training_t) and the noise
        # in training_loss both draw from the global RNG. fork_rng pins them without
        # perturbing the training RNG stream.
        fork_devices = [self.accelerator.device] if self.accelerator.device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices, enabled=self.eval_deterministic):
            if self.eval_deterministic:
                torch.manual_seed(self.eval_seed)
                if fork_devices:
                    torch.cuda.manual_seed_all(self.eval_seed)

            all_metrics = []
            has_action = None
            saved_video_path = None
            for i, idx in enumerate(eval_indices):
                sample = self._to_batched_eval_sample(self.val_dataset[idx])
                # Only save the stitched video for the first sample to avoid N mp4 dumps.
                metrics, video_path, sample_has_action = self._eval_single_sample(sample, save_video=(i == 0))
                all_metrics.append(metrics)
                if has_action is None:
                    has_action = sample_has_action
                if i == 0:
                    saved_video_path = video_path

        local_metrics = torch.stack(all_metrics).mean(dim=0, keepdim=True)  # [1, 11]
        gathered_metrics = self.accelerator.gather_for_metrics(local_metrics)
        mean_metrics = gathered_metrics[:, :7].mean(dim=0)
        action_l2_mean = gathered_metrics[:, 7].mean().item() if has_action else None
        action_l1_mean = gathered_metrics[:, 8].mean().item() if has_action else None
        loss_video_mean = gathered_metrics[:, 9].mean().item()
        loss_action_mean = gathered_metrics[:, 10].mean().item()

        if was_dit_training:
            self._set_dit_only_train_mode()

        result = {
            "val_loss": float(mean_metrics[0].item()),
            "psnr_rg": float(mean_metrics[1].item()),
            "ssim_rg": float(mean_metrics[2].item()),
            "psnr_rd": float(mean_metrics[3].item()),
            "ssim_rd": float(mean_metrics[4].item()),
            "psnr_dg": float(mean_metrics[5].item()),
            "ssim_dg": float(mean_metrics[6].item()),
            "video_path": saved_video_path,
        }
        if action_l2_mean is not None:
            result["action_l2"] = float(action_l2_mean)
        if action_l1_mean is not None:
            result["action_l1"] = float(action_l1_mean)
        # -1.0 is the sentinel written when the model does not emit that loss term.
        if loss_video_mean >= 0.0:
            result["loss_video"] = float(loss_video_mean)
        if loss_action_mean >= 0.0:
            result["loss_action"] = float(loss_action_mean)
        return result

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        if is_peft_model(model):
            raise RuntimeError("PEFT models must be saved as adapters, not native unmerged weights.")
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    def _save_adapter_checkpoint(self, step_tag: str):
        """Save only the LoRA adapter (small) + lineage metadata, not the 5B base."""
        import hashlib
        model = self.accelerator.unwrap_model(self.model)
        if not is_peft_model(model):
            raise RuntimeError("Adapter checkpoint saving requires a PeftModel.")
        zero_stage = self.accelerator.state.deepspeed_plugin.deepspeed_config.get(
            "zero_optimization", {}).get("stage", "unknown")
        if str(zero_stage) == "3":
            raise RuntimeError(
                "LoRA adapter saving supports ZeRO-1/2 only, not ZeRO-3 sharded parameters.")
        adapter_path = os.path.join(self.adapters_dir, step_tag)
        ensure_dir(adapter_path)
        if self.accelerator.is_main_process:
            model.save_pretrained(adapter_path, safe_serialization=True, is_main_process=True)
            lineage = {
                "schema_version": 1,
                "adapter_step": int(self.global_step),
                "base_checkpoint": str(Path(str(self.resume)).resolve()),
                "finetune": OmegaConf.to_container(self.finetune_cfg, resolve=True)
                             if hasattr(self.finetune_cfg, "get") else dict(self.finetune_cfg),
            }
            with open(os.path.join(adapter_path, "fastwam_lineage.json"), "w", encoding="utf-8") as h:
                json.dump(lineage, h, ensure_ascii=True, indent=2)
        return adapter_path

    def _save_trainer_state(self, state_path: str):
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
        }
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def save_checkpoint(self, save_weights: bool = True, save_state: bool = True):
        step_tag = f"step_{self.global_step:06d}"

        ckpt_path = None
        adapter_path = None
        state_path = None

        if save_weights:
            self.accelerator.wait_for_everyone()
            model = self.accelerator.unwrap_model(self.model)
            if is_peft_model(model):
                # LoRA: save small adapter + lineage, not the 5B base
                adapter_path = self._save_adapter_checkpoint(step_tag=step_tag)
            elif self.accelerator.is_main_process:
                ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
            self.accelerator.wait_for_everyone()

        if save_state:
            state_path = os.path.join(self.state_dir, step_tag)
            ensure_dir(state_path)
            self.accelerator.save_state(output_dir=state_path)
            if self.accelerator.is_main_process:
                self._save_trainer_state(state_path)
            self.accelerator.wait_for_everyone()

        return {"weights_path": ckpt_path, "adapter_path": adapter_path, "state_path": state_path}

    def load_training_state(self, state_dir: str):
        self.accelerator.load_state(input_dir=state_dir)
        state_file = Path(state_dir) / "trainer_state.json"
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.global_step = int(payload["global_step"])

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        if match:
            self.global_step = int(match.group(1))
        else:
            self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info("Loaded accelerate training state from %s at step=%d", state_dir, self.global_step)
        logger.warning(
            "State file `%s` is missing; dataloader progress resume is skipped.",
            state_file,
        )

    def train(self):
        self._set_dit_only_train_mode()

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()

        while self.global_step < self.max_steps:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                train_model = self.model if hasattr(self.model, "training_loss") else self.accelerator.unwrap_model(self.model)

                with self.accelerator.autocast():
                    loss, loss_dict = train_model.training_loss(sample)
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                    )
                    global_loss_metrics = {}
                    for key, value in loss_dict.items():
                        metric_tensor = torch.tensor(float(value), device=loss.device, dtype=torch.float32).reshape(1)
                        global_loss_metrics[key] = float(
                            self.accelerator.gather(metric_tensor).mean().item()
                        )
                    grad_norm_tensor = torch.tensor(grad_norm, device=loss.device, dtype=torch.float32)
                    global_grad_norm = float(self.accelerator.gather(grad_norm_tensor).mean().item())

                    current_lr = float(self.optimizer.param_groups[0]["lr"])

                    if self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join([f"{k}={v:.4f}" for k, v in sorted(global_loss_metrics.items())])
                            description += detail_str + " "
                        description += "lr=%.2e speed=%.2f step/s, %.2f samples/s eta=%s" % (
                            current_lr,
                            steps_per_sec,
                            steps_per_sec * self.batch_size * self.accelerator.num_processes,
                            eta_str,
                        )
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec * self.batch_size * self.accelerator.num_processes,
                        }
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        self._wandb_log(wandb_payload)

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            description = "[eval] step=%d val_loss=%.4f infer_psnr=%.4f infer_ssim=%.4f" % (
                                self.global_step,
                                metrics["val_loss"],
                                metrics["psnr_rd"],
                                metrics["ssim_rd"],
                            )
                            if "action_l2" in metrics:
                                description += " action_l2=%.4f" % metrics["action_l2"]
                            if "action_l1" in metrics:
                                description += " action_l1=%.4f" % metrics["action_l1"]
                            if "loss_video" in metrics:
                                description += " loss_video=%.4f" % metrics["loss_video"]
                            if "loss_action" in metrics:
                                description += " loss_action=%.4f" % metrics["loss_action"]
                            logger.info(description)
                            eval_payload = {
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                                "eval/ssim_rg": float(metrics["ssim_rg"]),
                                "eval/psnr_rd": float(metrics["psnr_rd"]),
                                "eval/ssim_rd": float(metrics["ssim_rd"]),
                                "eval/psnr_dg": float(metrics["psnr_dg"]),
                                "eval/ssim_dg": float(metrics["ssim_dg"]),
                            }
                            if "action_l2" in metrics:
                                eval_payload["eval/action_l2"] = float(metrics["action_l2"])
                            if "action_l1" in metrics:
                                eval_payload["eval/action_l1"] = float(metrics["action_l1"])
                            if "loss_video" in metrics:
                                eval_payload["eval/loss_video"] = float(metrics["loss_video"])
                            if "loss_action" in metrics:
                                eval_payload["eval/loss_action"] = float(metrics["loss_action"])
                            self._wandb_log(eval_payload)

                    save_w = self.save_every > 0 and self.global_step % self.save_every == 0
                    save_s = self.save_state_every > 0 and self.global_step % self.save_state_every == 0
                    if save_w or save_s:
                        ckpt_info = self.save_checkpoint(save_weights=save_w, save_state=save_s)
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if (
                        self.save_latest_state_every > 0
                        and self.global_step % self.save_latest_state_every == 0
                    ):
                        latest_state_path = os.path.join(self.state_dir, "latest")
                        ensure_dir(latest_state_path)
                        self.accelerator.save_state(output_dir=latest_state_path)
                        if self.accelerator.is_main_process:
                            self._save_trainer_state(latest_state_path)
                            logger.info(
                                "[ckpt-latest] step=%d state=%s",
                                self.global_step,
                                latest_state_path,
                            )
                        self.accelerator.wait_for_everyone()

                    if self.global_step >= self.max_steps:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        return

        ckpt_info = self.save_checkpoint()
        if self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d weights=%s state=%s",
                self.global_step,
                ckpt_info["weights_path"],
                ckpt_info["state_path"],
            )
        
