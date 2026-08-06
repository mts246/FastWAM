"""Small PEFT integration helpers for FastWAM fine-tuning.

This module deliberately owns only model topology and trainability.  Checkpoint
ordering, optimizer construction, and stage scheduling remain trainer concerns.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch.nn as nn


FASTWAM_MODULES_TO_SAVE = (
    "action_expert.action_encoder",
    "action_expert.head",
    "proprio_encoder",
)

_MISSING = object()


def _require_peft():
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "LoRA fine-tuning requires the optional training dependency "
            "`peft==0.17.1`. Plain and merged FastWAM inference do not require PEFT."
        ) from exc
    return LoraConfig, get_peft_model


def _cfg_get(config: Any, key: str, default: Any = _MISSING) -> Any:
    if config is None:
        if default is _MISSING:
            raise ValueError(f"missing fine-tune config field: {key}")
        return default
    if isinstance(config, Mapping) and key in config:
        return config[key]
    getter = getattr(config, "get", None)
    if callable(getter):
        value = getter(key, _MISSING)
        if value is not _MISSING:
            return value
    if hasattr(config, key):
        return getattr(config, key)
    if default is _MISSING:
        raise ValueError(f"missing fine-tune config field: {key}")
    return default


def is_peft_model(model: nn.Module) -> bool:
    """Return whether ``model`` is a high-level PEFT wrapper.

    This check intentionally does not import PEFT, keeping merged-only runtime
    and LeRobot server imports independent of the training dependency.
    """

    return any(
        cls.__module__.startswith("peft.") and cls.__name__.startswith("PeftModel")
        for cls in type(model).__mro__
    )


def unwrap_fastwam_model(model: nn.Module) -> nn.Module:
    """Return the FastWAM module underneath a PEFT wrapper.

    This does not merge LoRA weights.  The returned model still contains the
    PEFT-injected Linear layers until ``merge_and_unload`` is called.
    """

    while is_peft_model(model):
        model = model.get_base_model()
    return model


def _validate_fastwam_aliases(model: nn.Module) -> nn.Module:
    base = unwrap_fastwam_model(model)
    required = ("video_expert", "action_expert", "mot", "dit")
    missing = [name for name in required if not hasattr(base, name)]
    if missing:
        raise TypeError(f"model is missing FastWAM modules: {missing}")
    if base.dit is not base.mot:
        raise ValueError("FastWAM alias contract violated: `dit` is not `mot`.")
    mixtures = getattr(base.mot, "mixtures", None)
    if mixtures is None:
        raise TypeError("FastWAM `mot` has no `mixtures` mapping.")
    for expert_name in ("video", "action"):
        if expert_name not in mixtures:
            raise ValueError(f"FastWAM `mot.mixtures` has no {expert_name!r} expert.")
        if mixtures[expert_name] is not getattr(base, f"{expert_name}_expert"):
            raise ValueError(
                "FastWAM alias contract violated: "
                f"`{expert_name}_expert` is not `mot.mixtures[{expert_name!r}]`."
            )
    return base


def _validated_name_list(values: Sequence[str], field: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"`{field}` must be a non-empty sequence of strings.")
    result = tuple(values)
    if not result or any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"`{field}` must be a non-empty sequence of non-empty strings.")
    if len(set(result)) != len(result):
        raise ValueError(f"`{field}` contains duplicates: {result}")
    return result


def resolve_lora_target_modules(
    model: nn.Module,
    experts: Sequence[str],
    projections: Sequence[str],
    expected_count: int | None = None,
    expert_projections: Mapping[str, Sequence[str]] | None = None,
) -> tuple[str, ...]:
    """Resolve exact FastWAM Linear paths selected for LoRA.

    FastWAM exposes each expert both at the top level and through
    ``mot.mixtures``.  PEFT must receive one canonical path per physical
    Linear, otherwise alias traversal can silently double-count or miss a
    target.  The top-level expert aliases are the canonical registration paths
    in FastWAM, so this resolver builds and verifies those full names.
    """

    base = _validate_fastwam_aliases(model)
    expert_names = _validated_name_list(experts, "experts")
    default_projection_names = _validated_name_list(projections, "projections")
    invalid_experts = sorted(set(expert_names) - {"video", "action"})
    if invalid_experts:
        raise ValueError(f"unsupported LoRA experts: {invalid_experts}")
    if expert_projections is None:
        expert_projections = {}
    if not isinstance(expert_projections, Mapping):
        raise TypeError("`expert_projections` must be a mapping.")
    invalid_projection_experts = sorted(set(expert_projections) - set(expert_names))
    if invalid_projection_experts:
        raise ValueError(
            "expert projection overrides must be a subset of selected experts; "
            f"invalid={invalid_projection_experts}."
        )

    visible_modules = dict(base.named_modules())
    resolved: list[str] = []
    physical_ids: set[int] = set()
    derived_expected_count = 0

    for expert_name in expert_names:
        expert = getattr(base, f"{expert_name}_expert")
        blocks = getattr(expert, "blocks", None)
        if not isinstance(blocks, nn.ModuleList) or not blocks:
            raise TypeError(f"`{expert_name}_expert.blocks` must be a non-empty ModuleList.")
        projection_names = _validated_name_list(
            expert_projections.get(expert_name, default_projection_names),
            f"{expert_name}_projections",
        )
        derived_expected_count += len(blocks) * len(projection_names)

        for block_index, block in enumerate(blocks):
            for projection_name in projection_names:
                try:
                    projection = block.get_submodule(projection_name)
                except (AttributeError, KeyError) as exc:
                    raise ValueError(
                        f"LoRA projection does not exist: {expert_name}.blocks.{block_index}."
                        f"{projection_name}"
                    ) from exc
                if not isinstance(projection, nn.Linear):
                    raise TypeError(
                        "LoRA target must be nn.Linear, got "
                        f"{type(projection).__name__} at "
                        f"{expert_name}.blocks.{block_index}.{projection_name}."
                    )

                full_name = (
                    f"{expert_name}_expert.blocks.{block_index}.{projection_name}"
                )
                if visible_modules.get(full_name) is not projection:
                    raise ValueError(
                        "FastWAM canonical module path is not visible to PEFT: "
                        f"{full_name}."
                    )
                if id(projection) in physical_ids:
                    raise ValueError(
                        f"LoRA target resolves to a shared Linear more than once: {full_name}."
                    )
                physical_ids.add(id(projection))
                resolved.append(full_name)

    if len(resolved) != derived_expected_count:
        raise AssertionError(
            "internal LoRA target count mismatch: "
            f"resolved={len(resolved)}, expected={derived_expected_count}"
        )
    if expected_count is not None and len(resolved) != int(expected_count):
        raise ValueError(
            f"LoRA target count mismatch: resolved={len(resolved)}, "
            f"configured expected_count={int(expected_count)}."
        )
    return tuple(resolved)


def _validate_modules_to_save(model: nn.Module) -> tuple[str, ...]:
    base = unwrap_fastwam_model(model)
    visible_modules = dict(base.named_modules())
    for module_name in FASTWAM_MODULES_TO_SAVE:
        module = visible_modules.get(module_name)
        if not isinstance(module, nn.Linear):
            actual = "missing" if module is None else type(module).__name__
            raise TypeError(
                f"FastWAM modules_to_save target {module_name!r} must be nn.Linear; "
                f"got {actual}."
            )
    return FASTWAM_MODULES_TO_SAVE


def _resolve_expert_lora_overrides(
    lora_cfg: Any,
    *,
    experts: Sequence[str],
    default_rank: int,
    default_alpha: int,
    default_projections: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Resolve optional per-expert LoRA settings without exposing PEFT regexes."""

    raw_overrides = _cfg_get(lora_cfg, "expert_overrides", None)
    if raw_overrides is None:
        return {}
    if not isinstance(raw_overrides, Mapping):
        raise TypeError("`lora.expert_overrides` must be a mapping.")

    enabled_experts = set(experts)
    unsupported = set(raw_overrides) - {"action", "video"}
    if unsupported:
        raise ValueError(f"unsupported LoRA expert overrides: {sorted(unsupported)}")
    disabled = set(raw_overrides) - enabled_experts
    if disabled:
        raise ValueError(
            "LoRA expert overrides must be a subset of enabled experts; "
            f"disabled={sorted(disabled)}."
        )

    default_projection_names = _validated_name_list(
        default_projections, "projections"
    )
    resolved: dict[str, dict[str, Any]] = {}
    for expert_name in experts:
        if expert_name not in raw_overrides:
            continue
        override = raw_overrides[expert_name]
        if not isinstance(override, Mapping):
            raise TypeError(f"`lora.expert_overrides.{expert_name}` must be a mapping.")
        unknown = set(override) - {"rank", "alpha", "projections"}
        if unknown:
            raise ValueError(
                f"unknown LoRA override fields for {expert_name}: {sorted(unknown)}"
            )

        rank = _cfg_get(override, "rank", default_rank)
        alpha = _cfg_get(override, "alpha", default_alpha)
        projections = _validated_name_list(
            _cfg_get(override, "projections", default_projection_names),
            f"expert_overrides.{expert_name}.projections",
        )
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError(
                f"LoRA {expert_name} rank must be a positive integer, got {rank!r}."
            )
        if isinstance(alpha, bool) or not isinstance(alpha, int) or alpha <= 0:
            raise ValueError(
                f"LoRA {expert_name} alpha must be a positive integer, got {alpha!r}."
            )
        resolved[expert_name] = {
            "rank": rank,
            "alpha": alpha,
            "projections": projections,
        }
    return resolved


def _build_lora_config(model: nn.Module, finetune_cfg: Any) -> Any:
    LoraConfig, _ = _require_peft()
    lora_cfg = _cfg_get(finetune_cfg, "lora")
    if lora_cfg is None:
        raise ValueError("`finetune.lora` is required when `dit_mode: lora`.")

    experts = _cfg_get(lora_cfg, "experts", _cfg_get(finetune_cfg, "experts", None))
    projections = _cfg_get(
        lora_cfg,
        "projections",
        _cfg_get(finetune_cfg, "projections", None),
    )
    if experts is None or projections is None:
        raise ValueError("LoRA requires non-empty `experts` and `projections`.")
    rank = int(_cfg_get(lora_cfg, "rank", _cfg_get(lora_cfg, "r", 8)))
    alpha = int(_cfg_get(lora_cfg, "alpha", _cfg_get(lora_cfg, "lora_alpha", rank)))
    dropout = float(
        _cfg_get(lora_cfg, "dropout", _cfg_get(lora_cfg, "lora_dropout", 0.0))
    )
    if rank <= 0 or alpha <= 0:
        raise ValueError(f"LoRA rank and alpha must be positive, got rank={rank}, alpha={alpha}.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"LoRA dropout must be in [0,1), got {dropout}.")

    bias = str(_cfg_get(lora_cfg, "bias", "none"))
    if bias != "none":
        raise ValueError(
            "FastWAM LoRA currently supports only bias='none'; other PEFT bias "
            "modes would require a different trainability mask."
        )

    expert_overrides = _resolve_expert_lora_overrides(
        lora_cfg,
        experts=experts,
        default_rank=rank,
        default_alpha=alpha,
        default_projections=projections,
    )
    expert_projections = {
        expert_name: values["projections"]
        for expert_name, values in expert_overrides.items()
    }
    expected_count = _cfg_get(lora_cfg, "expected_target_count", None)
    target_modules = resolve_lora_target_modules(
        model,
        experts=experts,
        projections=projections,
        expected_count=expected_count,
        expert_projections=expert_projections,
    )
    modules_to_save = _validate_modules_to_save(model)
    # PEFT applies these patterns only after a module has already matched the
    # exact ``target_modules`` list. Compact expert suffixes are therefore both
    # safe and stable across the wrapper prefixes added during adapter reload.
    rank_pattern = {
        rf"{re.escape(expert_name)}_expert\..*": values["rank"]
        for expert_name, values in expert_overrides.items()
    }
    alpha_pattern = {
        rf"{re.escape(expert_name)}_expert\..*": values["alpha"]
        for expert_name, values in expert_overrides.items()
    }

    return LoraConfig(
        task_type=None,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias=bias,
        init_lora_weights=_cfg_get(lora_cfg, "init_lora_weights", True),
        target_modules=list(target_modules),
        modules_to_save=list(modules_to_save),
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
    )


def _set_saved_module_trainable(module: nn.Module, enabled: bool) -> None:
    """Handle both plain Linear and PEFT ModulesToSaveWrapper without internals."""

    original_module = getattr(module, "original_module", None)
    saved_modules = getattr(module, "modules_to_save", None)
    if isinstance(original_module, nn.Module) and isinstance(saved_modules, nn.ModuleDict):
        original_module.requires_grad_(False)
        active = set(getattr(module, "active_adapters", ()))
        for adapter_name, saved_module in saved_modules.items():
            is_active = not active or adapter_name in active
            saved_module.requires_grad_(bool(enabled and is_active))
            saved_module.train(bool(enabled and is_active))
        module.train(bool(enabled))
        return
    module.requires_grad_(bool(enabled))
    module.train(bool(enabled))


def apply_finetune_train_mode(model: nn.Module, finetune_cfg: Any) -> None:
    """Idempotently restore FastWAM train/eval state and requires-grad mask."""

    mode = str(_cfg_get(finetune_cfg, "dit_mode")).strip().lower()
    if mode not in {"frozen", "lora", "full"}:
        raise ValueError(f"unsupported finetune.dit_mode: {mode!r}")
    if mode == "lora" and not is_peft_model(model):
        raise TypeError("`dit_mode: lora` requires a PEFT-wrapped FastWAM model.")
    if mode != "lora" and is_peft_model(model):
        raise ValueError(f"PEFT-wrapped model is incompatible with `dit_mode: {mode}`.")

    base = _validate_fastwam_aliases(model)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    if mode == "full":
        base.mot.requires_grad_(True)
        base.mot.train()
    elif mode == "lora":
        # Keep the MoT in training mode so LoRA dropout follows its configured
        # semantics, while the frozen VAE/text encoder remain in eval mode.
        base.mot.train()
        for parameter_name, parameter in model.named_parameters():
            if any(part.startswith("lora_") for part in parameter_name.split(".")):
                parameter.requires_grad_(True)

    train_flags = {
        "action_expert.action_encoder": bool(
            _cfg_get(finetune_cfg, "train_action_encoder", True)
        ),
        "action_expert.head": bool(_cfg_get(finetune_cfg, "train_action_head", True)),
        "proprio_encoder": bool(
            _cfg_get(finetune_cfg, "train_proprio_encoder", True)
        ),
    }
    for module_name, enabled in train_flags.items():
        try:
            module = base.get_submodule(module_name)
        except AttributeError as exc:
            raise ValueError(f"FastWAM is missing fine-tune module: {module_name}") from exc
        _set_saved_module_trainable(module, enabled)


def configure_finetuning(model: nn.Module, finetune_cfg: Any) -> nn.Module:
    """Optionally wrap FastWAM with PEFT, then apply the configured train mask."""

    mode = str(_cfg_get(finetune_cfg, "dit_mode")).strip().lower()
    if mode == "lora" and not is_peft_model(model):
        _, get_peft_model = _require_peft()
        _validate_fastwam_aliases(model)
        model = get_peft_model(model, _build_lora_config(model, finetune_cfg))
        _validate_fastwam_aliases(model)
    apply_finetune_train_mode(model, finetune_cfg)
    return model


def trainable_parameter_summary(model: nn.Module) -> dict[str, Any]:
    """Return deterministic trainable/total parameter counts and names."""

    named_parameters = tuple(model.named_parameters())
    trainable = tuple(
        (name, parameter) for name, parameter in named_parameters if parameter.requires_grad
    )
    trainable_params = sum(parameter.numel() for _, parameter in trainable)
    total_params = sum(parameter.numel() for _, parameter in named_parameters)
    return {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_ratio": trainable_params / total_params if total_params else 0.0,
        # Verbose aliases keep this helper convenient outside the trainer.
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "trainable_parameter_names": tuple(name for name, _ in trainable),
    }
