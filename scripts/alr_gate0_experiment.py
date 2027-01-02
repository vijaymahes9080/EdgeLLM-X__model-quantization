"""ALR Gate 0 Experiment on local Qwen2.5-0.5B (CPU-only, offline).

Replaces a consecutive middle block group (layers 8..11, T=4 iterations) with
strictly parameter-/byte-/FLOP-matched recurrent variants over shared layer 8:
- B0: Original teacher layers 8..11 (reference)
- B4 (ALR-A): Ordinary layer-tied (0 extra params)
- B5: Depth-wise LoRA-relaxed (Relaxed Recursive style)
- B6 (ALR-B): Index-only phase-conditioned
- B7 (ALR-C): Compact state-conditioned (endpoint loss)
- B8 (ALR-E): Compact state-conditioned (trajectory-constrained loss)
- Neg1: B7 trained with randomized phase p_t
- Neg2: B8 trained with shuffled teacher trajectory targets

Runs state-intervention probes on trained B7 and B8:
- zero_state
- shuffle_state_iters (reversed iteration order)
- shuffle_state_batch (shifted from another held-out sentence)
- random_phase

Writes raw JSON report to research/alr_gate0_run/report.json and markdown summary
to research/alr_gate0_results.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.alr import (  # noqa: E402
    ALRConfig,
    ALRALayerTied,
    ALRLoRARelaxed,
    ALRPhaseConditioned,
    ALRStateConditioned,
    LossWeights,
    compute_alr_loss,
    count_parameters,
    estimate_jacobian_spectral_norm,
    estimate_macs_per_token,
    hidden_norm_growth,
    match_extra_param_budget,
    serialized_state_dict_bytes,
    tensor_storage_bytes,
    trajectory_metrics,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _qwen_layer_macs_per_token(cfg: Any) -> int:
    """Analytical MACs/token for one Qwen2DecoderLayer (linear projections only)."""
    h = int(cfg.hidden_size)
    i = int(cfg.intermediate_size)
    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    head_dim = h // n_q
    # Q, K, V, O + gate, up, down
    attn_proj = h * (n_q * head_dim) + 2 * h * (n_kv * head_dim) + (n_q * head_dim) * h
    mlp_proj = 3 * h * i
    return attn_proj + mlp_proj


def _qwen_layer_kv_bytes_per_token(cfg: Any, dtype_bytes: int = 2) -> int:
    """KV cache bytes per token per layer (K + V)."""
    head_dim = int(cfg.hidden_size) // int(cfg.num_attention_heads)
    return 2 * int(cfg.num_key_value_heads) * head_dim * dtype_bytes


def _causal_mask_4d(seq_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Upper-triangular additive causal mask [1, 1, L, L]."""
    mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, dtype=dtype, device=device)
    mask = torch.triu(mask, diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0)


def _call_decoder_layer(
    layer: nn.Module,
    hidden: torch.Tensor,
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    pos_ids: torch.Tensor,
    attn_mask: torch.Tensor,
) -> torch.Tensor:
    out = layer(
        hidden,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        position_embeddings=pos_emb,
        use_cache=False,
    )
    return out[0] if isinstance(out, tuple) else out


@dataclass
class SampleCache:
    text: str
    input_ids: torch.Tensor
    pos_ids: torch.Tensor
    pos_emb: tuple[torch.Tensor, torch.Tensor]
    attn_mask: torch.Tensor
    h_in: torch.Tensor  # input to start_layer
    target_traj: list[torch.Tensor]  # outputs of layers [start..end-1]
    teacher_logits: torch.Tensor  # [1, L, V]
    teacher_ce: float


def _load_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@torch.no_grad()
def _collect_teacher_cache(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    texts: list[str],
    start_layer: int,
    end_layer: int,
) -> list[SampleCache]:
    qwen = model.model
    caches: list[SampleCache] = []
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
        input_ids = enc["input_ids"]
        seq_len = int(input_ids.shape[1])
        pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        h = qwen.embed_tokens(input_ids)
        pos_emb = qwen.rotary_emb(h, pos_ids)
        attn_mask = _causal_mask_4d(seq_len, h.dtype, h.device)

        # Prefix layers 0..start_layer-1
        for idx in range(start_layer):
            h = _call_decoder_layer(qwen.layers[idx], h, pos_emb, pos_ids, attn_mask)
        h_in = h.detach().clone()

        # Target block group start_layer..end_layer-1
        targets: list[torch.Tensor] = []
        for idx in range(start_layer, end_layer):
            h = _call_decoder_layer(qwen.layers[idx], h, pos_emb, pos_ids, attn_mask)
            targets.append(h.detach().clone())

        # Suffix layers end_layer..L-1
        for idx in range(end_layer, len(qwen.layers)):
            h = _call_decoder_layer(qwen.layers[idx], h, pos_emb, pos_ids, attn_mask)
        h = qwen.norm(h)
        logits = model.lm_head(h).detach().clone()

        # Next-token cross-entropy loss
        if seq_len >= 2:
            shift_logits = logits[:, :-1, :].float()
            shift_labels = input_ids[:, 1:]
            ce = float(
                F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                ).item()
            )
        else:
            ce = float("nan")

        caches.append(
            SampleCache(
                text=text,
                input_ids=input_ids,
                pos_ids=pos_ids,
                pos_emb=(pos_emb[0].detach().clone(), pos_emb[1].detach().clone()),
                attn_mask=attn_mask,
                h_in=h_in,
                target_traj=targets,
                teacher_logits=logits,
                teacher_ce=ce,
            )
        )
    return caches


@torch.no_grad()
def _splice_logits_and_metrics(
    model: AutoModelForCausalLM,
    sample: SampleCache,
    h_group_out: torch.Tensor,
    end_layer: int,
) -> dict[str, float]:
    qwen = model.model
    h = h_group_out
    for idx in range(end_layer, len(qwen.layers)):
        h = _call_decoder_layer(
            qwen.layers[idx], h, sample.pos_emb, sample.pos_ids, sample.attn_mask
        )
    h = qwen.norm(h)
    student_logits = model.lm_head(h)

    t_logits = sample.teacher_logits.float()
    s_logits = student_logits.float()
    # KL(teacher || student) averaged over token positions
    p_t = F.softmax(t_logits, dim=-1)
    log_p_t = F.log_softmax(t_logits, dim=-1)
    log_p_s = F.log_softmax(s_logits, dim=-1)
    kl = float((p_t * (log_p_t - log_p_s)).sum(dim=-1).mean().item())

    if sample.input_ids.shape[1] >= 2:
        shift_logits = s_logits[:, :-1, :]
        shift_labels = sample.input_ids[:, 1:]
        ce = float(
            F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
            ).item()
        )
    else:
        ce = float("nan")
    return {"kl_to_teacher": kl, "ce_loss": ce}


def _make_variant(
    variant: str,
    shared_layer: nn.Module,
    cfg: ALRConfig,
) -> nn.Module:
    # Freeze shared base block R_phi so all variants share identical base weights
    for p in shared_layer.parameters():
        p.requires_grad_(False)
    if variant == "B4":
        return ALRALayerTied(shared_layer, cfg)
    if variant == "B5":
        return ALRLoRARelaxed(shared_layer, cfg)
    if variant == "B6":
        return ALRPhaseConditioned(shared_layer, cfg)
    if variant in ("B7", "B8", "Neg1", "Neg2"):
        return ALRStateConditioned(shared_layer, cfg)
    raise ValueError(f"Unknown variant: {variant}")


def _train_variant(
    variant: str,
    module: nn.Module,
    cal_samples: list[SampleCache],
    *,
    epochs: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    trainable = [p for p in module.parameters() if p.requires_grad]
    t0 = time.perf_counter()
    if not trainable or variant == "B4":
        return {"train_time_s": 0.0, "final_train_loss": 0.0, "loss_history": []}

    # Pre-pack calibration samples into a single padded tensor batch for fast CPU training
    max_cal_len = max(int(s.h_in.shape[1]) for s in cal_samples)
    n_cal = len(cal_samples)
    h_dim = int(cal_samples[0].h_in.shape[-1])
    cal_h_in = torch.zeros(n_cal, max_cal_len, h_dim, dtype=cal_samples[0].h_in.dtype)
    cal_valid = torch.zeros(n_cal, max_cal_len, 1, dtype=cal_samples[0].h_in.dtype)
    cal_pos_ids = torch.zeros(n_cal, max_cal_len, dtype=torch.long)
    cal_mask = torch.full(
        (n_cal, 1, max_cal_len, max_cal_len),
        torch.finfo(cal_samples[0].h_in.dtype).min,
        dtype=cal_samples[0].h_in.dtype,
    )
    n_steps = len(cal_samples[0].target_traj)
    cal_targets = [
        torch.zeros(n_cal, max_cal_len, h_dim, dtype=cal_samples[0].h_in.dtype)
        for _ in range(n_steps)
    ]
    for i, s in enumerate(cal_samples):
        L = int(s.h_in.shape[1])
        cal_h_in[i, :L] = s.h_in[0]
        cal_valid[i, :L] = 1.0
        cal_pos_ids[i, :L] = s.pos_ids[0]
        cal_mask[i, 0, :L, :L] = s.attn_mask[0, 0]
        # Allow padded query rows to attend to position 0 so softmax never produces NaN
        if L < max_cal_len:
            cal_mask[i, 0, L:, 0] = 0.0
        for t in range(n_steps):
            cal_targets[t][i, :L] = s.target_traj[t][0]
    cal_cos_list, cal_sin_list = [], []
    for i, s in enumerate(cal_samples):
        L = int(s.h_in.shape[1])
        c = torch.zeros(1, max_cal_len, s.pos_emb[0].shape[-1], dtype=s.pos_emb[0].dtype)
        si = torch.zeros(1, max_cal_len, s.pos_emb[1].shape[-1], dtype=s.pos_emb[1].dtype)
        c[:, :L] = s.pos_emb[0]
        si[:, :L] = s.pos_emb[1]
        c[:, L:] = 1.0
        cal_cos_list.append(c)
        cal_sin_list.append(si)
    cal_pos_emb = (torch.cat(cal_cos_list, dim=0), torch.cat(cal_sin_list, dim=0))

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    rng = torch.Generator(device="cpu").manual_seed(seed + 1000)
    loss_history: list[float] = []

    module.train()
    ctx = {
        "block_fn": lambda x: _call_decoder_layer(
            module.shared_block, x, cal_pos_emb, cal_pos_ids, cal_mask
        )
    }
    valid_denom = cal_valid.sum().clamp_min(1.0) * h_dim
    for _ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        intervention = {"random_phase": True, "generator": rng} if variant == "Neg1" else None
        _, traj_h, _ = module.forward_trajectory(
            cal_h_in, context=ctx, intervention=intervention
        )

        # Zero out padding positions before computing exact masked loss
        masked_traj_h = [h * cal_valid for h in traj_h]
        targets = cal_targets
        if variant == "Neg2":
            perm = torch.randperm(len(targets), generator=rng).tolist()
            targets = [targets[p] for p in perm]

        scale = (n_cal * max_cal_len * h_dim) / valid_denom
        if variant in ("B8", "Neg2"):
            loss_out = compute_alr_loss(
                student_hidden_traj=masked_traj_h,
                teacher_hidden_traj=targets,
                weights=LossWeights(
                    lambda_logits=0.0,
                    lambda_hidden=float(scale),
                    lambda_transition=float(0.5 * scale),
                    lambda_task=0.0,
                    lambda_stability=1e-3,
                ),
            )
            loss = loss_out.total
        else:
            loss_out = compute_alr_loss(
                student_hidden_traj=[masked_traj_h[-1]],
                teacher_hidden_traj=[targets[-1]],
                weights=LossWeights(
                    lambda_logits=0.0,
                    lambda_hidden=float(scale),
                    lambda_transition=0.0,
                    lambda_task=0.0,
                    lambda_stability=0.0,
                ),
            )
            loss = loss_out.total

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        opt.step()
        loss_history.append(float(loss.detach().item()))

    return {
        "train_time_s": float(time.perf_counter() - t0),
        "final_train_loss": float(loss_history[-1]) if loss_history else 0.0,
        "loss_history": loss_history,
    }


def _align_state_seq_len(state: torch.Tensor, target_len: int) -> torch.Tensor:
    cur_len = state.shape[1]
    if cur_len == target_len:
        return state
    if cur_len > target_len:
        return state[:, :target_len, :]
    reps = (target_len + cur_len - 1) // cur_len
    return state.repeat(1, reps, 1)[:, :target_len, :]


@torch.no_grad()
def _evaluate_variant(
    variant: str,
    module: nn.Module,
    model: AutoModelForCausalLM,
    held_samples: list[SampleCache],
    end_layer: int,
    *,
    run_interventions: bool,
    seed: int,
) -> dict[str, Any]:
    module.eval()
    final_mses, mean_mses, final_coss, mean_coss = [], [], [], []
    kls, ces, growth_ratios, latencies_ms = [], [], [], []
    cached_state_trajs: list[list[torch.Tensor]] = []

    for sample in held_samples:
        ctx = {
            "block_fn": lambda x, s=sample: _call_decoder_layer(
                module.shared_block, x, s.pos_emb, s.pos_ids, s.attn_mask
            )
        }
        t0 = time.perf_counter()
        out, traj_h, traj_s = module.forward_trajectory(sample.h_in, context=ctx)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        tm = trajectory_metrics(traj_h, sample.target_traj)
        final_mses.append(tm["final_mse"])
        mean_mses.append(tm["mean_mse"])
        final_coss.append(tm["final_cosine"])
        mean_coss.append(tm["mean_cosine"])
        growth_ratios.append(hidden_norm_growth(traj_h)["growth_ratio"])

        spliced = _splice_logits_and_metrics(model, sample, out, end_layer)
        kls.append(spliced["kl_to_teacher"])
        ces.append(spliced["ce_loss"])
        if traj_s:
            cached_state_trajs.append(traj_s)

    # Jacobian spectral-norm proxy on first held-out sample
    s0 = held_samples[0]
    ctx0 = {
        "block_fn": lambda x: _call_decoder_layer(
            module.shared_block, x, s0.pos_emb, s0.pos_ids, s0.attn_mask
        )
    }
    jac_sigma = estimate_jacobian_spectral_norm(
        lambda x: module.forward_trajectory(x, context=ctx0)[0],
        s0.h_in,
        num_power_iters=4,
        eps=1e-2,
        seed=seed,
    )

    mean_ce = float(np.nanmean(ces))
    base_metrics = {
        "heldout_final_mse": float(np.mean(final_mses)),
        "heldout_mean_mse": float(np.mean(mean_mses)),
        "heldout_final_cosine": float(np.mean(final_coss)),
        "heldout_mean_cosine": float(np.mean(mean_coss)),
        "heldout_kl_to_teacher": float(np.mean(kls)),
        "heldout_ce_loss": mean_ce,
        "heldout_ppl": float(math.exp(mean_ce)) if np.isfinite(mean_ce) and mean_ce < 50 else float("inf"),
        "norm_growth_ratio": float(np.mean(growth_ratios)),
        "jacobian_spectral_proxy": float(jac_sigma),
        "wall_latency_ms_per_sample": float(np.mean(latencies_ms)),
    }

    interventions: dict[str, dict[str, float]] = {}
    if run_interventions and isinstance(module, ALRStateConditioned) and cached_state_trajs:
        rng = torch.Generator(device="cpu").manual_seed(seed + 5000)
        modes = ["zero_state", "shuffle_state_iters", "shuffle_state_batch", "random_phase"]
        for mode in modes:
            m_mses, m_kls = [], []
            for idx, sample in enumerate(held_samples):
                ctx = {
                    "block_fn": lambda x, s=sample: _call_decoder_layer(
                        module.shared_block, x, s.pos_emb, s.pos_ids, s.attn_mask
                    )
                }
                if mode == "zero_state":
                    interv: dict[str, Any] = {"zero_state": True}
                elif mode == "shuffle_state_iters":
                    rev_seq = list(reversed(cached_state_trajs[idx]))
                    interv = {"override_state_seq": rev_seq}
                elif mode == "shuffle_state_batch":
                    other = cached_state_trajs[(idx + 1) % len(cached_state_trajs)]
                    aligned = [_align_state_seq_len(st, sample.h_in.shape[1]) for st in other]
                    interv = {"override_state_seq": aligned}
                else:
                    interv = {"random_phase": True, "generator": rng}

                out_i, traj_h_i, _ = module.forward_trajectory(
                    sample.h_in, context=ctx, intervention=interv
                )
                m_mses.append(trajectory_metrics(traj_h_i, sample.target_traj)["final_mse"])
                m_kls.append(
                    _splice_logits_and_metrics(model, sample, out_i, end_layer)["kl_to_teacher"]
                )

            avg_mse = float(np.mean(m_mses))
            avg_kl = float(np.mean(m_kls))
            interventions[mode] = {
                "final_mse": avg_mse,
                "delta_final_mse": avg_mse - base_metrics["heldout_final_mse"],
                "kl_to_teacher": avg_kl,
                "delta_kl_to_teacher": avg_kl - base_metrics["heldout_kl_to_teacher"],
            }

    return {"metrics": base_metrics, "interventions": interventions}


def _aggregate_seed_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = list(runs[0]["metrics"].keys())
    agg_metrics: dict[str, float] = {}
    agg_std: dict[str, float] = {}
    for k in keys:
        vals = [r["metrics"][k] for r in runs]
        agg_metrics[k] = float(np.mean(vals))
        agg_std[k] = float(np.std(vals))

    agg_interv: dict[str, dict[str, float]] = {}
    if runs[0]["interventions"]:
        for mode in runs[0]["interventions"]:
            agg_interv[mode] = {}
            for mk in runs[0]["interventions"][mode]:
                agg_interv[mode][mk] = float(np.mean([r["interventions"][mode][mk] for r in runs]))

    return {
        "metrics_mean": agg_metrics,
        "metrics_std": agg_std,
        "interventions_mean": agg_interv,
        "train_time_s_mean": float(np.mean([r["train_time_s"] for r in runs])),
        "num_seeds": len(runs),
    }


def _write_markdown_report(report: dict[str, Any], out_path: Path) -> None:
    meta = report["manifest"]
    teacher = report["teacher_reference"]
    variants = report["variants_summary"]
    budget = report["param_budget_matching"]
    gates = report["gates"]

    lines = [
        "# ALR Gate 0 Results — Qwen2.5-0.5B Local CPU Experiment",
        "",
        "## Evidence Labels",
        "- Hardware / runtime / hashes / benchmark metrics: `LOCAL MEASUREMENT`",
        "- Analytical MACs/FLOPs & KV cache estimates: `MATHEMATICAL ESTIMATE`",
        "- Literature references: `PUBLISHED RESULT`",
        "- Unrun 2 GB physical target & reasoning/factual eval: `PENDING VALIDATION`",
        "",
        "## 1. Reproducibility Manifest (`LOCAL MEASUREMENT`)",
        f"- **Git commit:** `{meta['git_sha']}`",
        f"- **Checkpoint:** `{meta['checkpoint_path']}` (`{meta['checkpoint_bytes']:,}` B BF16, SHA-256 `{meta['checkpoint_sha256']}`)",
        f"- **Replaced block group:** Layers `{meta['start_layer']}–{meta['end_layer'] - 1}` (`T={meta['num_iterations']}` iterations over shared `layer_{meta['start_layer']}`)",
        f"- **KV cache policy:** `{meta['kv_policy']}` (shared across loop iterations: `1x` vs `T x`)",
        f"- **Calibration split:** `{meta['calibration_path']}` ({meta['calibration_count']} sentences, SHA-256 `{meta['calibration_sha256']}`)",
        f"- **Held-out split:** `{meta['heldout_path']}` ({meta['heldout_count']} sentences, SHA-256 `{meta['heldout_sha256']}`, disjoint verified: `{meta['splits_disjoint']}`)",
        f"- **Seeds:** `{meta['seeds']}` | **Epochs:** `{meta['epochs']}` | **LR:** `{meta['lr']}`",
        f"- **Runtime:** Python `{meta['python']}`, torch `{meta['torch']}`, numpy `{meta['numpy']}`, transformers `{meta['transformers']}`, safetensors `{meta['safetensors']}`, psutil `{meta['psutil']}`",
        f"- **Peak system RSS:** `{report['peak_rss_mb']:.2f} MiB` | **Total wall time:** `{report['total_wall_time_s']:.2f} s`",
        "",
        "## 2. Parameter / Byte Budget Matching (`LOCAL MEASUREMENT`)",
        f"- `B7` (`ALR-C`) extra params: **`{budget['target_b7_extra_params']:,}`**",
        f"- `B5` (LoRA-relaxed, `r={budget['lora_rank']}`) extra params: **`{budget['b5_extra_params']:,}`**",
        f"- `B6` (`ALR-B` phase MLP, `hidden={budget['phase_mlp_hidden']}`) extra params: **`{budget['b6_extra_params']:,}`**",
        "",
        "## 3. Results Table (Mean Across Seeds)",
        "",
        "| ID | Extra Params | Stored Tensor B | Extra Serialized B | MACs/tok (est.) | State B (16 tok) | Val Final MSE | Val Mean MSE | Val Final Cos | KL to Teacher | Held-out PPL (rel Δ) | State-Shuffle Δ MSE | Norm Growth (t=T/t=1) | Jac Proxy | Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| B0 (teacher) | 0 | {teacher['group_tensor_bytes_fp32']:,} | 0 | {teacher['group_macs_per_token']:,} | 0 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | {teacher['heldout_ppl']:.2f} (0.00%) | — | — | — | — |",
    ]

    for vid in ["B4", "B5", "B6", "B7", "B8", "Neg1", "Neg2"]:
        v = variants[vid]
        m = v["metrics_mean"]
        rel_ppl = 100.0 * (m["heldout_ppl"] - teacher["heldout_ppl"]) / max(teacher["heldout_ppl"], 1e-9)
        shuf_delta = "—"
        if v["interventions_mean"]:
            shuf_delta = f"{v['interventions_mean']['shuffle_state_batch']['delta_final_mse']:+.4f}"
        lines.append(
            f"| {vid} | {v['extra_params']:,} | {v['stored_tensor_bytes']:,} | {v['extra_serialized_bytes']:,} | "
            f"{v['macs_per_token']:,} | {v['state_bytes_16tok']:,} | "
            f"{m['heldout_final_mse']:.4f} | {m['heldout_mean_mse']:.4f} | {m['heldout_final_cosine']:.4f} | "
            f"{m['heldout_kl_to_teacher']:.4f} | {m['heldout_ppl']:.2f} ({rel_ppl:+.2f}%) | "
            f"{shuf_delta} | {m['norm_growth_ratio']:.3f} | {m['jacobian_spectral_proxy']:.3f} | {m['wall_latency_ms_per_sample']:.1f} |"
        )

    lines.extend([
        "",
        "## 4. State-Intervention Probes (`LOCAL MEASUREMENT`)",
        "",
        "| Variant | Zero `s_t` Δ MSE | Zero `s_t` Δ KL | Shuffle-Iter `s_t` Δ MSE | Shuffle-Iter `s_t` Δ KL | Shuffle-Batch `s_t` Δ MSE | Shuffle-Batch `s_t` Δ KL | Random `p_t` Δ MSE | Random `p_t` Δ KL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for vid in ["B7", "B8"]:
        iv = variants[vid]["interventions_mean"]
        lines.append(
            f"| {vid} | {iv['zero_state']['delta_final_mse']:+.5f} | {iv['zero_state']['delta_kl_to_teacher']:+.5f} | "
            f"{iv['shuffle_state_iters']['delta_final_mse']:+.5f} | {iv['shuffle_state_iters']['delta_kl_to_teacher']:+.5f} | "
            f"{iv['shuffle_state_batch']['delta_final_mse']:+.5f} | {iv['shuffle_state_batch']['delta_kl_to_teacher']:+.5f} | "
            f"{iv['random_phase']['delta_final_mse']:+.5f} | {iv['random_phase']['delta_kl_to_teacher']:+.5f} |"
        )

    lines.extend([
        "",
        "## 5. Acceptance Gates A–G Evaluation",
        "",
        "| Gate | Criterion | Status | Evidence |",
        "|---|---|---|---|",
    ])
    for g_id, g_info in gates.items():
        lines.append(f"| {g_id} | {g_info['criterion']} | **{g_info['status']}** | {g_info['evidence']} |")

    lines.extend([
        "",
        "## 6. Verdict",
        f"**{report['verdict']}**",
        "",
        report["verdict_rationale"],
        "",
        "## 7. Critical Interpretation & Caveats (`LOCAL MEASUREMENT` Scrutiny)",
        f"- **Tiny calibration/held-out split:** `{meta['calibration_path']}` ({meta['calibration_count']} sentences) and `{meta['heldout_path']}` ({meta['heldout_count']} sentences) are strictly disjoint, but far too small to prove broad generalization or factual recall (`Gate C: PENDING VALIDATION`).",
        f"- **Frozen `R_phi` and `Gate D`:** Replacing {meta['end_layer'] - meta['start_layer']} layers (`{meta['start_layer']}–{meta['end_layer'] - 1}`) with 1 frozen `layer_{meta['start_layer']}` + ~{budget['target_b7_extra_params']:,} extra params yielded `{gates['Gate D']['status']}` on Gate D (`{gates['Gate D']['evidence']}`).",
        "- **State-intervention & negative-control nuance:** Always check `shuffle_state_iters`, `shuffle_state_batch` ΔKL (not just ΔMSE), and `Neg2` (shuffled targets) before claiming task-progress recurrence.",
        f"- **FP32 vs BF16 accounting:** Weights were evaluated in FP32 on CPU (original checkpoint is BF16, `{meta['checkpoint_bytes']:,}` B). Peak process RSS was `{report['peak_rss_mb']:.2f} MiB` on a {meta['ram_total_gib']:.2f} GiB dev machine; physical 2 GB validation remains `PENDING VALIDATION`.",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="ALR Gate 0 Qwen2.5-0.5B experiment")
    parser.add_argument("--start-layer", type=int, default=8)
    parser.add_argument("--end-layer", type=int, default=12)
    parser.add_argument("--state-dim", type=int, default=16)
    parser.add_argument("--phase-dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--kv-policy", choices=["shared_1x", "per_iter_Tx"], default="shared_1x")
    parser.add_argument("--out-dir", type=str, default="research/alr_gate0_run")
    parser.add_argument("--md-out", type=str, default="research/alr_gate0_results.md")
    args = parser.parse_args()

    t_global_start = time.perf_counter()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    def update_peak_rss() -> None:
        nonlocal peak_rss_mb
        rss = proc.memory_info().rss / (1024.0 * 1024.0)
        if rss > peak_rss_mb:
            peak_rss_mb = rss

    model_dir = REPO_ROOT / "models" / "qwen2.5-0.5b"
    ckpt_path = model_dir / "model.safetensors"
    cal_path = REPO_ROOT / "research" / "calibration.txt"
    held_path = REPO_ROOT / "research" / "heldout.txt"

    cal_texts = _load_lines(cal_path)
    held_texts = _load_lines(held_path)
    splits_disjoint = len(set(cal_texts) & set(held_texts)) == 0
    if not splits_disjoint:
        raise RuntimeError("Calibration and held-out splits overlap!")

    print(f"[ALR Gate 0] Loading local Qwen2.5-0.5B from {model_dir} (offline)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    update_peak_rss()

    num_iterations = args.end_layer - args.start_layer
    hidden_size = int(model.config.hidden_size)
    layer_macs = _qwen_layer_macs_per_token(model.config)
    group_tensor_bytes_fp32 = sum(
        tensor_storage_bytes(model.model.layers[i]) for i in range(args.start_layer, args.end_layer)
    )
    kv_per_layer_tok = _qwen_layer_kv_bytes_per_token(model.config, dtype_bytes=2)

    print(
        f"[ALR Gate 0] Caching teacher trajectories for layers {args.start_layer}..{args.end_layer - 1}...",
        flush=True,
    )
    cal_samples = _collect_teacher_cache(model, tokenizer, cal_texts, args.start_layer, args.end_layer)
    held_samples = _collect_teacher_cache(model, tokenizer, held_texts, args.start_layer, args.end_layer)
    update_peak_rss()

    teacher_ce = float(np.nanmean([s.teacher_ce for s in held_samples]))
    teacher_ppl = float(math.exp(teacher_ce))
    budget = match_extra_param_budget(hidden_size, num_iterations, args.state_dim, args.phase_dim)
    print(f"[ALR Gate 0] Teacher held-out CE={teacher_ce:.4f}, PPL={teacher_ppl:.2f}", flush=True)
    print(f"[ALR Gate 0] Matched extra param budget: {budget}", flush=True)

    variant_order = ["B4", "B5", "B6", "B7", "B8", "Neg1", "Neg2"]
    variants_raw: dict[str, list[dict[str, Any]]] = {v: [] for v in variant_order}
    variants_meta: dict[str, dict[str, Any]] = {}

    cfg = ALRConfig(
        hidden_size=hidden_size,
        num_iterations=num_iterations,
        max_iterations=num_iterations,
        state_dim=args.state_dim,
        phase_dim=args.phase_dim,
        kv_policy=args.kv_policy,
        residual_mode="full",
        guard_overflow=True,
    )

    shared_layer = model.model.layers[args.start_layer]
    for vid in variant_order:
        seeds_to_run = [args.seeds[0]] if vid == "B4" else args.seeds
        for seed in seeds_to_run:
            _set_seed(seed)
            mod = _make_variant(vid, shared_layer, cfg)
            if vid not in variants_meta:
                extra_params = mod.extra_parameter_count()
                stored_bytes = tensor_storage_bytes(mod)
                base_bytes = tensor_storage_bytes(shared_layer)
                extra_ser = max(0, serialized_state_dict_bytes(mod) - serialized_state_dict_bytes(shared_layer))
                macs_info = estimate_macs_per_token(
                    vid if vid not in ("Neg1", "Neg2") else "B7",
                    hidden_size=hidden_size,
                    num_iterations=num_iterations,
                    state_dim=args.state_dim,
                    phase_dim=args.phase_dim,
                    lora_rank=budget["lora_rank"],
                    phase_mlp_hidden=budget["phase_mlp_hidden"],
                    block_macs_per_token=layer_macs,
                )
                kv_mult = 1 if args.kv_policy == "shared_1x" else num_iterations
                variants_meta[vid] = {
                    "extra_params": extra_params,
                    "stored_tensor_bytes": stored_bytes,
                    "base_tensor_bytes": base_bytes,
                    "extra_serialized_bytes": extra_ser,
                    "macs_per_token": macs_info["total_macs_per_token"],
                    "flops_per_token": macs_info["total_flops_per_token"],
                    "state_bytes_16tok": mod.state_bytes(batch_size=1, seq_len=16, dtype=torch.float32),
                    "kv_bytes_per_token_bf16": kv_per_layer_tok * kv_mult,
                }

            train_info = _train_variant(
                vid, mod, cal_samples, epochs=args.epochs, lr=args.lr, seed=seed
            )
            eval_info = _evaluate_variant(
                vid,
                mod,
                model,
                held_samples,
                args.end_layer,
                run_interventions=(vid in ("B7", "B8")),
                seed=seed,
            )
            update_peak_rss()
            m = eval_info["metrics"]
            print(
                f"  [{vid} seed={seed}] mse={m['heldout_final_mse']:.4f} "
                f"cos={m['heldout_final_cosine']:.4f} kl={m['heldout_kl_to_teacher']:.4f} "
                f"ppl={m['heldout_ppl']:.2f} train={train_info['train_time_s']:.2f}s",
                flush=True,
            )
            variants_raw[vid].append(
                {
                    "seed": seed,
                    "train_time_s": train_info["train_time_s"],
                    "final_train_loss": train_info["final_train_loss"],
                    "metrics": m,
                    "interventions": eval_info["interventions"],
                }
            )

    variants_summary: dict[str, Any] = {}
    for vid in variant_order:
        agg = _aggregate_seed_runs(variants_raw[vid])
        agg.update(variants_meta[vid])
        agg["per_seed"] = variants_raw[vid]
        variants_summary[vid] = agg

    # Evaluate Gates A..G honestly
    b4_m = variants_summary["B4"]["metrics_mean"]
    b5_m = variants_summary["B5"]["metrics_mean"]
    b6_m = variants_summary["B6"]["metrics_mean"]
    b7_m = variants_summary["B7"]["metrics_mean"]
    b8_m = variants_summary["B8"]["metrics_mean"]
    b7_shuf_mse = variants_summary["B7"]["interventions_mean"]["shuffle_state_batch"]["delta_final_mse"]
    b8_shuf_mse = variants_summary["B8"]["interventions_mean"]["shuffle_state_batch"]["delta_final_mse"]

    b7_beats_all_mse = (
        b7_m["heldout_final_mse"] < b4_m["heldout_final_mse"]
        and b7_m["heldout_final_mse"] < b5_m["heldout_final_mse"]
        and b7_m["heldout_final_mse"] < b6_m["heldout_final_mse"]
    )
    b7_beats_all_kl = (
        b7_m["heldout_kl_to_teacher"] < b4_m["heldout_kl_to_teacher"]
        and b7_m["heldout_kl_to_teacher"] < b5_m["heldout_kl_to_teacher"]
        and b7_m["heldout_kl_to_teacher"] < b6_m["heldout_kl_to_teacher"]
    )
    b7_state_sensitive = b7_shuf_mse > 1e-3
    gate_a_pass = b7_beats_all_mse and b7_beats_all_kl and b7_state_sensitive

    gate_b_pass = b8_m["heldout_mean_mse"] < b7_m["heldout_mean_mse"]
    b7_rel_ppl = 100.0 * (b7_m["heldout_ppl"] - teacher_ppl) / max(teacher_ppl, 1e-9)
    b8_rel_ppl = 100.0 * (b8_m["heldout_ppl"] - teacher_ppl) / max(teacher_ppl, 1e-9)
    gate_d_pass = min(b7_rel_ppl, b8_rel_ppl) <= 2.0

    gates = {
        "Gate A": {
            "criterion": "B7 (ALR-C) beats B4, B5, B6 at matched bytes/FLOPs and degrades under s_t shuffle",
            "status": "PASS" if gate_a_pass else "FAIL",
            "evidence": (
                f"MSE B7={b7_m['heldout_final_mse']:.4f} vs B4={b4_m['heldout_final_mse']:.4f}, "
                f"B5={b5_m['heldout_final_mse']:.4f}, B6={b6_m['heldout_final_mse']:.4f}; "
                f"KL B7={b7_m['heldout_kl_to_teacher']:.4f} vs B4={b4_m['heldout_kl_to_teacher']:.4f}, "
                f"B5={b5_m['heldout_kl_to_teacher']:.4f}, B6={b6_m['heldout_kl_to_teacher']:.4f}; "
                f"shuffle_batch ΔMSE={b7_shuf_mse:+.5f}"
            ),
        },
        "Gate B": {
            "criterion": "B8 (ALR-E) improves held-out mean trajectory error over B7",
            "status": "PASS" if gate_b_pass else "FAIL",
            "evidence": (
                f"Mean MSE B8={b8_m['heldout_mean_mse']:.4f} vs B7={b7_m['heldout_mean_mse']:.4f}; "
                f"B8 shuffle_batch ΔMSE={b8_shuf_mse:+.5f}"
            ),
        },
        "Gate C": {
            "criterion": "Reasoning & factual recall within ≤ 1 pp degradation",
            "status": "PENDING VALIDATION",
            "evidence": "Out of Gate 0 scope (small 10-sentence local probe; no full benchmark suite).",
        },
        "Gate D": {
            "criterion": "Relative perplexity increase ≤ 2% vs original teacher",
            "status": "PASS" if gate_d_pass else "FAIL",
            "evidence": (
                f"Teacher PPL={teacher_ppl:.2f}; B7={b7_m['heldout_ppl']:.2f} ({b7_rel_ppl:+.2f}%); "
                f"B8={b8_m['heldout_ppl']:.2f} ({b8_rel_ppl:+.2f}%)"
            ),
        },
        "Gate E": {
            "criterion": "Adaptive depth (Stage 6) measurable compute/latency win",
            "status": "PENDING VALIDATION",
            "evidence": "Deferred to Stage 6 per approved plan (only fixed T=4 evaluated in Gate 0).",
        },
        "Gate F": {
            "criterion": "Total physical system RAM ≤ 2,048 MiB",
            "status": "PENDING VALIDATION",
            "evidence": f"Host is 15.34 GiB dev machine (peak process RSS={peak_rss_mb:.2f} MiB); no physical 2 GB target.",
        },
        "Gate G": {
            "criterion": "100% offline inference",
            "status": "PASS",
            "evidence": "Loaded with local_files_only=True; unit test monkeypatches socket.create_connection.",
        },
    }

    if gate_a_pass and gate_b_pass:
        verdict = "CONTINUE TO GATE 1 (PROVISIONAL)"
        rationale = (
            "B7 (ALR-C) outperformed matched B4/B5/B6 baselines with non-trivial state-shuffle sensitivity, "
            "and trajectory training (B8) improved held-out mean trajectory error. "
            "Next step: scale up calibration data and evaluate Gate C/D rigorously before claiming broader gains."
        )
    elif gate_b_pass and not gate_a_pass:
        verdict = "HOLD / STOP (GATE A FAILED — TRAJECTORY LOSS HELPED, STATE HYPOTHESIS UNPROVEN)"
        rationale = (
            "B8 (ALR-E) improved held-out mean trajectory error over B7, but B7 (ALR-C) did not decisively "
            "beat all matched baselines (B4, B5, B6) and/or lacked strong s_t-shuffle sensitivity under this "
            "frozen-block CPU Gate 0 setup. Do not scale to 32B without first resolving the bottleneck."
        )
    else:
        verdict = "STOP / REJECT UNDER CURRENT GATE 0 SETUP"
        rationale = (
            "Under strictly matched extra parameter/byte budgets on frozen Qwen2.5-0.5B layer 8 (T=4), "
            "B7 (ALR-C) did not meet Gate A (beating B4/B5/B6 with strong state-shuffle sensitivity). "
            "Per the pre-registered stop conditions, halt progression to larger models unless a stronger "
            "formulation or unfrozen R_phi training hypothesis is explicitly approved."
        )

    total_wall = float(time.perf_counter() - t_global_start)
    report = {
        "manifest": {
            "git_sha": _git_sha(),
            "checkpoint_path": str(ckpt_path.relative_to(REPO_ROOT)),
            "checkpoint_bytes": ckpt_path.stat().st_size,
            "checkpoint_sha256": _sha256_file(ckpt_path),
            "calibration_path": str(cal_path.relative_to(REPO_ROOT)),
            "calibration_count": len(cal_texts),
            "calibration_sha256": _sha256_file(cal_path),
            "heldout_path": str(held_path.relative_to(REPO_ROOT)),
            "heldout_count": len(held_texts),
            "heldout_sha256": _sha256_file(held_path),
            "splits_disjoint": splits_disjoint,
            "start_layer": args.start_layer,
            "end_layer": args.end_layer,
            "num_iterations": num_iterations,
            "state_dim": args.state_dim,
            "phase_dim": args.phase_dim,
            "kv_policy": args.kv_policy,
            "epochs": args.epochs,
            "lr": args.lr,
            "seeds": args.seeds,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "psutil": psutil.__version__,
            "transformers": __import__("transformers").__version__,
            "safetensors": __import__("safetensors").__version__,
            "platform": platform.platform(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "ram_total_gib": round(psutil.virtual_memory().total / (1024**3), 2),
            "cli": " ".join(sys.argv),
        },
        "teacher_reference": {
            "group_tensor_bytes_fp32": group_tensor_bytes_fp32,
            "group_macs_per_token": layer_macs * num_iterations,
            "heldout_ce_loss": teacher_ce,
            "heldout_ppl": teacher_ppl,
            "kv_bytes_per_token_bf16_4layers": kv_per_layer_tok * num_iterations,
        },
        "param_budget_matching": budget,
        "variants_summary": variants_summary,
        "gates": gates,
        "verdict": verdict,
        "verdict_rationale": rationale,
        "peak_rss_mb": peak_rss_mb,
        "total_wall_time_s": total_wall,
    }

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = REPO_ROOT / args.md_out
    _write_markdown_report(report, md_path)

    print(f"[ALR Gate 0] Done in {total_wall:.2f}s | Peak RSS: {peak_rss_mb:.2f} MiB")
    print(f"[ALR Gate 0] Verdict: {verdict}")
    print(f"[ALR Gate 0] Wrote {report_path} and {md_path}")


if __name__ == "__main__":
    main()
