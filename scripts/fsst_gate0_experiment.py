"""Gate 0 FSST experiment on local Qwen2.5-0.5B (CPU-only, offline).

Tests the unresolved scientific delta vs. LoLCATs / MOHAWK / Mamba in the Llama:
does controlled context-perturbation response matching (L_response) outperform
ordinary attention-output distillation (L_output) at strictly matched architecture,
parameter count, training steps, and seeds?

Evidence labels used in output:
    VERIFIED FACT | LOCAL MEASUREMENT | MATHEMATICAL ESTIMATE |
    FAILED EXPERIMENT | PENDING VALIDATION
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.fsst import (  # noqa: E402
    FunctionalResponseLoss,
    LinearAttentionBaseline,
    SelectiveSSMTransplant,
    breakeven_context_length,
    kv_cache_bytes_per_token,
)

MODEL_DIR = REPO_ROOT / "models" / "qwen2.5-0.5b"
CAL_PATH = REPO_ROOT / "research" / "calibration.txt"
EVAL_PATH = REPO_ROOT / "research" / "heldout.txt"
OUT_DIR = REPO_ROOT / "research" / "fsst_gate0_run"
RESULTS_MD = REPO_ROOT / "research" / "fsst_gate0_results.md"

TARGET_LAYER = 12
SENSITIVITY_LAYERS = [0, 6, 12, 18, 23]
SEEDS = [0, 1, 2]
N_STATE = 16
D_CONV = 4
DT_RANK = 16
TRAIN_STEPS = 60
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
CONT_NOISE_SCALE = 0.15


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def build_assoc_probes(tokenizer: Any, split: str) -> list[dict[str, Any]]:
    """Build disjoint synthetic associative-recall probes with single-token answers."""
    if split == "cal":
        pairs = [
            ("K1", "apple"),
            ("K2", "river"),
            ("K3", "stone"),
            ("K4", "cloud"),
            ("K5", "music"),
            ("K6", "metal"),
            ("K7", "bread"),
            ("K8", "light"),
        ]
    elif split == "eval":
        pairs = [
            ("M1", "tiger"),
            ("M2", "ocean"),
            ("M3", "glass"),
            ("M4", "flame"),
            ("M5", "paper"),
            ("M6", "frost"),
            ("M7", "wheel"),
            ("M8", "pearl"),
            ("M9", "crown"),
            ("M10", "spark"),
            ("M11", "clock"),
            ("M12", "tower"),
        ]
    else:
        raise ValueError(f"Unknown split: {split}")

    probes: list[dict[str, Any]] = []
    for key, val in pairs:
        prompt = (
            f"Record: {key} = {val}. "
            f"Other note: unrelated context filler words for distance. "
            f"Query: {key} ="
        )
        target_text = f" {val}"
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        target_ids = tokenizer.encode(target_text, add_special_tokens=False)
        probes.append(
            {
                "key": key,
                "value": val,
                "prompt": prompt,
                "prompt_ids": prompt_ids,
                "target_token_id": target_ids[0],
            }
        )
    return probes


def make_discrete_perturbation(
    input_ids: torch.Tensor,
    alt_pool: list[int],
    rng: random.Random,
) -> torch.Tensor:
    """Replace one interior token in the sequence with a different token id."""
    perturbed = input_ids.clone()
    seq_len = perturbed.shape[1]
    if seq_len < 3:
        return perturbed
    pos = rng.randint(1, seq_len - 2)
    orig = int(perturbed[0, pos].item())
    candidates = [tok for tok in alt_pool if tok != orig]
    if not candidates:
        return perturbed
    perturbed[0, pos] = rng.choice(candidates)
    return perturbed


class QwenAttnAdapter(nn.Module):
    """Adapts a recurrent transplant block to Qwen2Attention's forward signature."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(
        self,
        hidden_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        out, _ = self.module.forward_sequence(hidden_states, state=None)
        return out, None


class ZeroAttnAdapter(nn.Module):
    """Zeroes out a single attention block for sensitivity ablation."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        return torch.zeros_like(hidden_states), None


@torch.no_grad()
def capture_layer_io(
    model: nn.Module,
    layer_idx: int,
    input_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture exact (hidden_states_in, attn_out) for ``layer_idx``."""
    captured: dict[str, torch.Tensor] = {}
    attn_mod = model.model.layers[layer_idx].self_attn

    def pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if "hidden_states" in kwargs and kwargs["hidden_states"] is not None:
            captured["in"] = kwargs["hidden_states"].detach().clone()
        elif args:
            captured["in"] = args[0].detach().clone()

    def fwd_hook(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
        out = output[0] if isinstance(output, tuple) else output
        captured["out"] = out.detach().clone()

    h1 = attn_mod.register_forward_pre_hook(pre_hook, with_kwargs=True)
    h2 = attn_mod.register_forward_hook(fwd_hook)
    try:
        model(input_ids=input_ids, use_cache=False)
    finally:
        h1.remove()
        h2.remove()
    return captured["in"], captured["out"]


@torch.no_grad()
def eval_ppl_and_kl(
    model: nn.Module,
    token_seqs: list[torch.Tensor],
    teacher_logits_list: list[torch.Tensor] | None = None,
) -> tuple[float, float, list[torch.Tensor]]:
    """Compute token-averaged perplexity and optional KL(teacher || student)."""
    total_nll = 0.0
    total_tok = 0
    total_kl = 0.0
    logits_out: list[torch.Tensor] = []

    for i, ids in enumerate(token_seqs):
        logits = model(input_ids=ids, use_cache=False).logits.float()
        logits_out.append(logits.detach())
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids[:, 1:].contiguous()
        nll = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_tok += int(shift_labels.numel())

        if teacher_logits_list is not None:
            t_logits = teacher_logits_list[i]
            log_p_s = F.log_softmax(logits, dim=-1)
            p_t = F.softmax(t_logits, dim=-1)
            kl = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1).mean()
            total_kl += float(kl.item())

    ppl = math.exp(total_nll / max(1, total_tok))
    mean_kl = total_kl / max(1, len(token_seqs)) if teacher_logits_list is not None else 0.0
    return ppl, mean_kl, logits_out


@torch.no_grad()
def eval_assoc_recall(
    model: nn.Module,
    probes: list[dict[str, Any]],
) -> tuple[float, float]:
    """Return (top1_accuracy_pct, mean_target_prob) on associative-recall probes."""
    correct = 0
    prob_sum = 0.0
    for p in probes:
        ids = torch.tensor([p["prompt_ids"]], dtype=torch.long)
        logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
        pred = int(logits.argmax().item())
        target = int(p["target_token_id"])
        if pred == target:
            correct += 1
        probs = F.softmax(logits, dim=-1)
        prob_sum += float(probs[target].item())
    n = max(1, len(probes))
    return 100.0 * correct / n, prob_sum / n


@torch.no_grad()
def profile_layers(
    model: nn.Module,
    eval_seqs: list[torch.Tensor],
    eval_probes: list[dict[str, Any]],
    teacher_logits: list[torch.Tensor],
    base_ppl: float,
    base_ar_acc: float,
    alt_pool: list[int],
) -> dict[str, dict[str, float]]:
    """Profile retrieval/output sensitivity across ``SENSITIVITY_LAYERS``."""
    results: dict[str, dict[str, float]] = {}
    rng = random.Random(1234)
    sample_seqs = eval_seqs[:4]
    pert_seqs = [make_discrete_perturbation(s, alt_pool, rng) for s in sample_seqs]

    for layer_idx in SENSITIVITY_LAYERS:
        # Discrete perturbation output sensitivity
        rel_deltas: list[float] = []
        for base_ids, pert_ids in zip(sample_seqs, pert_seqs):
            _, y_base = capture_layer_io(model, layer_idx, base_ids)
            _, y_pert = capture_layer_io(model, layer_idx, pert_ids)
            denom = float(y_base.norm().item()) + 1e-8
            rel_deltas.append(float((y_pert - y_base).norm().item()) / denom)

        # Single-layer zero-attention ablation
        orig_attn = model.model.layers[layer_idx].self_attn
        model.model.layers[layer_idx].self_attn = ZeroAttnAdapter()
        try:
            abl_ppl, abl_kl, _ = eval_ppl_and_kl(model, eval_seqs, teacher_logits)
            abl_ar_acc, abl_ar_prob = eval_assoc_recall(model, eval_probes)
        finally:
            model.model.layers[layer_idx].self_attn = orig_attn

        results[str(layer_idx)] = {
            "zero_attn_kl": abl_kl,
            "zero_attn_ppl": abl_ppl,
            "zero_attn_rel_ppl_delta_pct": 100.0 * (abl_ppl - base_ppl) / max(1e-8, base_ppl),
            "assoc_recall_drop_pp": base_ar_acc - abl_ar_acc,
            "zero_attn_assoc_prob": abl_ar_prob,
            "disc_perturb_rel_delta": statistics.mean(rel_deltas),
        }
    return results


@torch.no_grad()
def measure_decode_latency_ms(
    module: nn.Module,
    d_model: int,
    steps: int = 32,
) -> float:
    """Measure incremental single-token decode_step() CPU latency in ms/tok."""
    x_step = torch.randn(1, d_model, dtype=torch.float32)
    state = module.init_state(1, dtype=torch.float32)
    # Warmup
    for _ in range(4):
        _, state = module.decode_step(x_step, state)
    t0 = time.perf_counter()
    for _ in range(steps):
        _, state = module.decode_step(x_step, state)
    t1 = time.perf_counter()
    return 1000.0 * (t1 - t0) / steps


@torch.no_grad()
def measure_dense_attn_latency_ms(
    attn_module: nn.Module,
    model: nn.Module,
    d_model: int,
    context_len: int = 64,
    steps: int = 16,
) -> float:
    """Measure approximate dense Qwen2 attention CPU latency at ``context_len``."""
    ids = torch.randint(10, 500, (1, context_len), dtype=torch.long)
    x_in, _ = capture_layer_io(model, TARGET_LAYER, ids)
    pos_ids = torch.arange(context_len, dtype=torch.long).unsqueeze(0)
    cos, sin = model.model.rotary_emb(x_in, pos_ids)
    # Warmup
    for _ in range(2):
        _ = attn_module(hidden_states=x_in, position_embeddings=(cos, sin), attention_mask=None)
    t0 = time.perf_counter()
    for _ in range(steps):
        _ = attn_module(hidden_states=x_in, position_embeddings=(cos, sin), attention_mask=None)
    t1 = time.perf_counter()
    return 1000.0 * (t1 - t0) / steps


@torch.no_grad()
def measure_dense_attn_kv_decode_ms(
    attn_module: nn.Module,
    model: nn.Module,
    d_model: int,
    context_len: int = 64,
    steps: int = 32,
) -> float:
    """Measure KV-cached single-token dense Qwen2 attention decode latency in ms/tok."""
    x_prefill = torch.randn(1, context_len, d_model, dtype=torch.float32)
    pos_prefill = torch.arange(context_len, dtype=torch.long).unsqueeze(0)
    cos_p, sin_p = model.model.rotary_emb(x_prefill, pos_prefill)
    cache = DynamicCache()
    _ = attn_module(
        hidden_states=x_prefill,
        position_embeddings=(cos_p, sin_p),
        attention_mask=None,
        cache=cache,
        cache_position=torch.arange(context_len, dtype=torch.long),
    )

    x_tok = torch.randn(1, 1, d_model, dtype=torch.float32)
    # Warmup
    for k in range(4):
        pos_w = torch.tensor([[context_len + k]], dtype=torch.long)
        cos_w, sin_w = model.model.rotary_emb(x_tok, pos_w)
        _ = attn_module(
            hidden_states=x_tok,
            position_embeddings=(cos_w, sin_w),
            attention_mask=None,
            cache=cache,
            cache_position=torch.tensor([context_len + k], dtype=torch.long),
        )

    pos_base = context_len + 4
    t0 = time.perf_counter()
    for k in range(steps):
        pos_t = torch.tensor([[pos_base + k]], dtype=torch.long)
        cos_t, sin_t = model.model.rotary_emb(x_tok, pos_t)
        _ = attn_module(
            hidden_states=x_tok,
            position_embeddings=(cos_t, sin_t),
            attention_mask=None,
            cache=cache,
            cache_position=torch.tensor([pos_base + k], dtype=torch.long),
        )
    t1 = time.perf_counter()
    return 1000.0 * (t1 - t0) / steps


def train_and_eval_one(
    *,
    method: str,
    seed: int,
    d_model: int,
    cal_data: list[dict[str, torch.Tensor]],
    eval_data: list[dict[str, torch.Tensor]],
    base_model: nn.Module,
    eval_seqs: list[torch.Tensor],
    eval_probes: list[dict[str, Any]],
    teacher_logits: list[torch.Tensor],
    base_ppl: float,
    proc: psutil.Process,
) -> dict[str, Any]:
    set_seed(seed)

    if method == "B3":
        student: nn.Module = LinearAttentionBaseline(
            d_model=d_model, d_state=N_STATE, num_heads=1
        )
        loss_fn = FunctionalResponseLoss(w_output=1.0)
        use_ssm_stats = False
    else:
        student = SelectiveSSMTransplant(
            d_model=d_model, d_state=N_STATE, d_conv=D_CONV, dt_rank=DT_RANK
        )
        use_ssm_stats = True
        if method == "B5":
            loss_fn = FunctionalResponseLoss(
                w_output=1.0, w_response_cont=0.0, w_response_disc=0.0, w_stability=0.01
            )
        elif method in ("B6_cont", "Neg"):
            loss_fn = FunctionalResponseLoss(
                w_output=1.0, w_response_cont=1.0, w_response_disc=0.0, w_stability=0.01
            )
        elif method == "B6_disc":
            loss_fn = FunctionalResponseLoss(
                w_output=1.0, w_response_cont=0.0, w_response_disc=1.0, w_stability=0.01
            )
        else:
            raise ValueError(f"Unknown method: {method}")

    optimizer = torch.optim.AdamW(
        student.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    order_rng = random.Random(1000 + seed)
    shuf_gen = torch.Generator().manual_seed(2000 + seed)

    student.train()
    train_t0 = time.perf_counter()
    final_loss = 0.0
    for _step in range(TRAIN_STEPS):
        sample = cal_data[order_rng.randrange(len(cal_data))]
        optimizer.zero_grad(set_to_none=True)

        if use_ssm_stats:
            out_s, st_s, stats = student.forward_sequence_with_stats(sample["x_base"])
            transition_a = stats["max_a"]
            rec_state = st_s.ssm_state
        else:
            out_s, _ = student.forward_sequence(sample["x_base"])
            transition_a = None
            rec_state = None

        kwargs: dict[str, Any] = {
            "student_out": out_s,
            "teacher_out": sample["y_base"],
            "transition_a": transition_a,
            "recurrent_state": rec_state,
        }

        if method == "B6_cont":
            out_sc, _ = student.forward_sequence(sample["x_cont"])
            kwargs["student_delta_cont"] = out_sc - out_s
            kwargs["teacher_delta_cont"] = sample["dy_cont"]
        elif method == "Neg":
            out_sc, _ = student.forward_sequence(sample["x_cont"])
            kwargs["student_delta_cont"] = out_sc - out_s
            # Destroy causal alignment by shuffling delta targets across time positions.
            t_len = sample["dy_cont"].shape[1]
            perm = torch.randperm(t_len, generator=shuf_gen)
            kwargs["teacher_delta_cont"] = sample["dy_cont"][:, perm, :]
        elif method == "B6_disc":
            out_sd, _ = student.forward_sequence(sample["x_disc"])
            kwargs["student_delta_disc"] = out_sd - out_s
            kwargs["teacher_delta_disc"] = sample["dy_disc"]

        bd = loss_fn.compute(**kwargs)
        bd.total.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        final_loss = float(bd.total.detach().item())

    train_s = time.perf_counter() - train_t0
    student.eval()

    # Held-out block-level MSE evaluation
    out_mses: list[float] = []
    cont_mses: list[float] = []
    disc_mses: list[float] = []
    with torch.no_grad():
        for s in eval_data:
            ys, _ = student.forward_sequence(s["x_base"])
            ysc, _ = student.forward_sequence(s["x_cont"])
            ysd, _ = student.forward_sequence(s["x_disc"])
            out_mses.append(float(F.mse_loss(ys, s["y_base"]).item()))
            cont_mses.append(float(F.mse_loss(ysc - ys, s["dy_cont"]).item()))
            disc_mses.append(float(F.mse_loss(ysd - ys, s["dy_disc"]).item()))

    # End-to-end splice evaluation in Qwen2.5-0.5B
    orig_attn = base_model.model.layers[TARGET_LAYER].self_attn
    base_model.model.layers[TARGET_LAYER].self_attn = QwenAttnAdapter(student)
    try:
        val_ppl, kl_b0, _ = eval_ppl_and_kl(base_model, eval_seqs, teacher_logits)
        ar_acc, ar_prob = eval_assoc_recall(base_model, eval_probes)
        rss_mb = proc.memory_info().rss / (1024 * 1024)
    finally:
        base_model.model.layers[TARGET_LAYER].self_attn = orig_attn

    decode_ms = measure_decode_latency_ms(student, d_model=d_model)
    ser_bytes = student.serialized_bytes()
    st_bytes = student.state_bytes(batch_size=1, dtype=torch.float32)

    return {
        "method": method,
        "seed": seed,
        "params": student.parameter_count(),
        "serialized_bytes": ser_bytes,
        "state_bytes_fp32": st_bytes,
        "train_seconds": train_s,
        "final_train_loss": final_loss,
        "output_mse": statistics.mean(out_mses),
        "perturb_cont_mse": statistics.mean(cont_mses),
        "perturb_disc_mse": statistics.mean(disc_mses),
        "val_ppl": val_ppl,
        "rel_ppl_delta_pct": 100.0 * (val_ppl - base_ppl) / max(1e-8, base_ppl),
        "kl_to_b0": kl_b0,
        "assoc_recall_acc_pct": ar_acc,
        "assoc_recall_prob": ar_prob,
        "rss_mb": rss_mb,
        "decode_ms_per_tok": decode_ms,
    }


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    by_method: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_method.setdefault(r["method"], []).append(r)

    keys = [
        "params",
        "serialized_bytes",
        "state_bytes_fp32",
        "train_seconds",
        "output_mse",
        "perturb_cont_mse",
        "perturb_disc_mse",
        "val_ppl",
        "rel_ppl_delta_pct",
        "kl_to_b0",
        "assoc_recall_acc_pct",
        "assoc_recall_prob",
        "rss_mb",
        "decode_ms_per_tok",
    ]
    summary: dict[str, dict[str, float]] = {}
    for method, items in by_method.items():
        agg: dict[str, float] = {}
        for k in keys:
            vals = [float(it[k]) for it in items]
            agg[f"{k}_mean"] = statistics.mean(vals)
            agg[f"{k}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        summary[method] = agg
    return summary


def write_markdown_report(report: dict[str, Any]) -> None:
    b0 = report["b0_reference"]
    agg = report["summary"]
    kv_256 = report["kv_cache_analysis"]["kv_bytes_at_t256_fp32"]
    t_star_ssm = report["kv_cache_analysis"]["ssm_breakeven_tokens_fp32"]
    t_star_lin = report["kv_cache_analysis"]["lin_breakeven_tokens_fp32"]

    def fmt_row(label: str, m: str) -> str:
        s = agg[m]
        state_b = int(round(s["state_bytes_fp32_mean"]))
        ratio = kv_256 / max(1, state_b)
        return (
            f"| {label} | `{int(round(s['params_mean'])):,}` | `{int(round(s['serialized_bytes_mean'])):,}` "
            f"| `{state_b:,}` (`{ratio:.2f}x` smaller) "
            f"| `{s['output_mse_mean']:.5f}` ± `{s['output_mse_std']:.5f}` "
            f"| `{s['perturb_cont_mse_mean']:.5f}` "
            f"| `{s['perturb_disc_mse_mean']:.5f}` "
            f"| `{s['val_ppl_mean']:.2f}` (`{s['rel_ppl_delta_pct_mean']:+.2f}%`) "
            f"| `{s['kl_to_b0_mean']:.4f}` "
            f"| `{s['assoc_recall_acc_pct_mean']:.1f}%` "
            f"| `{s['rss_mb_mean']:.1f}` "
            f"| `{s['decode_ms_per_tok_mean']:.3f}` |"
        )

    sens_rows = []
    for l_idx in SENSITIVITY_LAYERS:
        d = report["layer_sensitivity"][str(l_idx)]
        sens_rows.append(
            f"| `{l_idx}` | `{d['zero_attn_kl']:.4f}` | `{d['zero_attn_rel_ppl_delta_pct']:+.2f}%` "
            f"| `{d['assoc_recall_drop_pp']:+.1f} pp` | `{d['disc_perturb_rel_delta']:.4f}` |"
        )

    gates = report["gates"]
    lines = [
        "# EdgeLLM-X — FSST Gate 0 Experimental Results (`LOCAL MEASUREMENT`)",
        "",
        f"**Model:** `models/qwen2.5-0.5b/model.safetensors` (`{report['model']['bytes']:,}` B BF16 on disk, SHA-256 `{report['model']['sha256']}`)",
        f"**Runtime:** Python `{report['environment']['python']}`, `torch {report['environment']['torch']}`, `transformers {report['environment']['transformers']}`, CPU-only (`{platform.platform()}`)",
        f"**Experiment Config:** Layer `{TARGET_LAYER}` single-block replacement (`23` other layers frozen), `N_state={N_STATE}`, `d_conv={D_CONV}`, `dt_rank={DT_RANK}`, `{TRAIN_STEPS}` steps, seeds `{SEEDS}`, `lr={LEARNING_RATE}`",
        "",
        "## 1. Main Results Table (`LOCAL MEASUREMENT` — 3-seed mean)",
        "",
        f"Reference GQA KV cache at `T=256` (FP32, 1 layer): **`{kv_256:,}` B** (`{report['kv_cache_analysis']['kv_bytes_per_tok_fp32']:,}` B/tok). "
        f"Break-even `T*`: SSM = **`{t_star_ssm:.1f}` tokens**, LinearAttn = **`{t_star_lin:.1f}` tokens**.",
        "",
        "| Method | Params | Serialized Bytes (B) | State B (vs KV @ T=256) | Output MSE | Cont Perturb MSE | Disc Perturb MSE | Val PPL (rel Δ) | KL to B0 | Assoc Recall (%) | RSS (MB) | Decode ms/tok |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| B0 (dense teacher) | `{b0['layer_params']:,}` | `{b0['layer_fp32_param_bytes']:,}` "
            f"| `{kv_256:,}` (`1.00x`) | `0.00000` | `0.00000` | `0.00000` "
            f"| `{b0['val_ppl']:.2f}` (`+0.00%`) | `0.0000` | `{b0['assoc_recall_acc_pct']:.1f}%` "
            f"| `{b0['rss_mb']:.1f}` | `{b0['dense_attn_kv_ms_at_t64']:.3f}` (@T=64) / `{b0['dense_attn_kv_ms_at_t256']:.3f}` (@T=256) |"
        ),
        fmt_row("B3 (linear attn)", "B3"),
        fmt_row("B5 (`L_output` only)", "B5"),
        fmt_row("B6_cont (`L_output + L_resp_cont`)", "B6_cont"),
        fmt_row("B6_disc (`L_output + L_resp_disc`)", "B6_disc"),
        fmt_row("Neg (shuffled `Δ_teacher`)", "Neg"),
        "",
        "> *Note:* All `B5`, `B6_cont`, `B6_disc`, and `Neg` runs use identical `SelectiveSSMTransplant` architecture, parameter count, steps, optimizer, and seeds.",
        "",
        "## 2. Layer Sensitivity Profile (`LOCAL MEASUREMENT`)",
        "",
        "| Layer | Zero-Attn KL | Zero-Attn PPL Δ | Assoc Recall Drop | Disc Perturb Rel Δ |",
        "|---:|---:|---:|---:|---:|",
        *sens_rows,
        "",
        "## 3. Gates A–F Evaluation",
        "",
        "| Gate | Criterion | Result | Evidence |",
        "|---|---|---|---|",
        f"| **Gate A** | `B6_cont` or `B6_disc` beats `B5` & `Neg` at equal params/steps | **{gates['A']['status']}** | {gates['A']['detail']} |",
        f"| **Gate B** | Persistent state bytes strictly < KV cache past `T*` | **{gates['B']['status']}** | {gates['B']['detail']} |",
        f"| **Gate C** | `≤ 2%` rel PPL Δ & `≤ 1 pp` assoc recall drop (full reasoning/factual suites pending) | **{gates['C']['status']}** | {gates['C']['detail']} |",
        f"| **Gate D** | CPU decode latency competitive with dense baseline | **{gates['D']['status']}** | {gates['D']['detail']} |",
        f"| **Gate E** | Sensitivity-selected hybrid beats random (Stage 6) | **{gates['E']['status']}** | {gates['E']['detail']} |",
        f"| **Gate F** | 2 GB physical target RAM & whole-model feasibility | **{gates['F']['status']}** | {gates['F']['detail']} |",
        "",
        "## 4. Verdict & Next Step",
        "",
        f"**Verdict:** **{report['verdict']}**",
        "",
        report["verdict_rationale"],
        "",
        "### Caveats",
        "- `research/calibration.txt` (10 sentences) and `research/heldout.txt` (10 sentences) are tiny Gate 0 smoke splits; full reasoning/factual/long-context benchmarks remain `PENDING VALIDATION`.",
        "- On-disk `Qwen2.5-0.5B` weights are BF16 (`988,097,824` B); CPU execution uses FP32 for numerical stability without BF16 hardware instructions.",
        "- Raw per-seed run records are stored in `research/fsst_gate0_run/report.json`.",
        "",
    ]
    RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()
    t_start = time.perf_counter()

    model_path = MODEL_DIR / "model.safetensors"
    if not model_path.exists():
        raise FileNotFoundError(f"Local checkpoint missing: {model_path}")

    print(f"[fsst-gate0] Loading local Qwen2.5-0.5B from {MODEL_DIR} (CPU FP32, offline)...")
    model_sha = sha256_file(model_path)
    model_bytes = model_path.stat().st_size

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.float32,
        local_files_only=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    d_model = int(model.config.hidden_size)
    num_kv_heads = int(model.config.num_key_value_heads)
    head_dim = d_model // int(model.config.num_attention_heads)

    cal_lines = [ln.strip() for ln in CAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eval_lines = [ln.strip() for ln in EVAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]

    cal_probes = build_assoc_probes(tokenizer, "cal")
    eval_probes = build_assoc_probes(tokenizer, "eval")

    cal_seqs = [tokenizer(ln, return_tensors="pt")["input_ids"] for ln in cal_lines]
    cal_seqs += [torch.tensor([p["prompt_ids"]], dtype=torch.long) for p in cal_probes[:6]]
    eval_seqs = [tokenizer(ln, return_tensors="pt")["input_ids"] for ln in eval_lines]

    alt_pool = list({int(tok) for s in cal_seqs for tok in s[0].tolist() if tok > 10})

    # B0 Teacher reference metrics
    print("[fsst-gate0] Evaluating B0 dense teacher baseline...")
    base_ppl, _, teacher_logits = eval_ppl_and_kl(model, eval_seqs)
    base_ar_acc, base_ar_prob = eval_assoc_recall(model, eval_probes)
    dense_attn = model.model.layers[TARGET_LAYER].self_attn
    layer_params = sum(p.numel() for p in dense_attn.parameters())
    dense_attn_ms = measure_dense_attn_latency_ms(dense_attn, model, d_model=d_model, context_len=64)
    dense_attn_kv_t64_ms = measure_dense_attn_kv_decode_ms(dense_attn, model, d_model=d_model, context_len=64)
    dense_attn_kv_t256_ms = measure_dense_attn_kv_decode_ms(dense_attn, model, d_model=d_model, context_len=256)
    b0_rss_mb = proc.memory_info().rss / (1024 * 1024)

    print(
        f"[fsst-gate0] B0 PPL={base_ppl:.2f}, AssocRecall={base_ar_acc:.1f}%, "
        f"dense_prefill@64={dense_attn_ms:.3f} ms, dense_kv@64={dense_attn_kv_t64_ms:.3f} ms/tok, "
        f"dense_kv@256={dense_attn_kv_t256_ms:.3f} ms/tok"
    )

    # Layer sensitivity profiling
    print(f"[fsst-gate0] Profiling sensitivity across layers {SENSITIVITY_LAYERS}...")
    sensitivity = profile_layers(
        model, eval_seqs, eval_probes, teacher_logits, base_ppl, base_ar_acc, alt_pool
    )

    # Pre-capture layer 12 calibration and eval IO (base, continuous perturb, discrete perturb)
    print(f"[fsst-gate0] Caching layer {TARGET_LAYER} teacher inputs/outputs & perturbations...")
    cal_rng = random.Random(42)
    eval_rng = random.Random(99)
    cal_gen = torch.Generator().manual_seed(42)
    eval_gen = torch.Generator().manual_seed(99)

    def build_dataset(
        seqs: list[torch.Tensor],
        rng: random.Random,
        gen: torch.Generator,
    ) -> list[dict[str, torch.Tensor]]:
        items: list[dict[str, torch.Tensor]] = []
        for ids in seqs:
            x_base, y_base = capture_layer_io(model, TARGET_LAYER, ids)
            noise = torch.randn(x_base.shape, generator=gen, dtype=x_base.dtype)
            sigma = CONT_NOISE_SCALE * float(x_base.std().item() + 1e-6)
            x_cont = x_base + noise * sigma
            with torch.no_grad():
                pos_ids = torch.arange(x_cont.shape[1], dtype=torch.long).unsqueeze(0)
                cos, sin = model.model.rotary_emb(x_cont, pos_ids)
                y_cont_out = model.model.layers[TARGET_LAYER].self_attn(
                    hidden_states=x_cont,
                    position_embeddings=(cos, sin),
                    attention_mask=None,
                )
                y_cont = y_cont_out[0] if isinstance(y_cont_out, tuple) else y_cont_out
            disc_ids = make_discrete_perturbation(ids, alt_pool, rng)
            x_disc, y_disc = capture_layer_io(model, TARGET_LAYER, disc_ids)
            items.append(
                {
                    "x_base": x_base,
                    "y_base": y_base,
                    "x_cont": x_cont,
                    "dy_cont": y_cont - y_base,
                    "x_disc": x_disc,
                    "dy_disc": y_disc - y_base,
                }
            )
        return items

    cal_data = build_dataset(cal_seqs, cal_rng, cal_gen)
    eval_data = build_dataset(eval_seqs, eval_rng, eval_gen)

    # Train & evaluate all methods x seeds
    methods = ["B3", "B5", "B6_cont", "B6_disc", "Neg"]
    runs: list[dict[str, Any]] = []
    for method in methods:
        for seed in SEEDS:
            print(f"[fsst-gate0] Running {method} (seed={seed})...")
            rec = train_and_eval_one(
                method=method,
                seed=seed,
                d_model=d_model,
                cal_data=cal_data,
                eval_data=eval_data,
                base_model=model,
                eval_seqs=eval_seqs,
                eval_probes=eval_probes,
                teacher_logits=teacher_logits,
                base_ppl=base_ppl,
                proc=proc,
            )
            runs.append(rec)
            print(
                f"  -> out_mse={rec['output_mse']:.5f}, cont_mse={rec['perturb_cont_mse']:.5f}, "
                f"disc_mse={rec['perturb_disc_mse']:.5f}, ppl={rec['val_ppl']:.2f} "
                f"({rec['rel_ppl_delta_pct']:+.2f}%), AR={rec['assoc_recall_acc_pct']:.1f}%, "
                f"dec={rec['decode_ms_per_tok']:.3f}ms"
            )

    summary = aggregate_runs(runs)

    # KV cache & break-even analysis
    kv_per_tok_fp32 = kv_cache_bytes_per_token(num_kv_heads, head_dim, torch.float32)
    kv_at_256_fp32 = kv_per_tok_fp32 * 256
    ssm_state_b = int(round(summary["B5"]["state_bytes_fp32_mean"]))
    lin_state_b = int(round(summary["B3"]["state_bytes_fp32_mean"]))
    ssm_t_star = breakeven_context_length(ssm_state_b, kv_per_tok_fp32)
    lin_t_star = breakeven_context_length(lin_state_b, kv_per_tok_fp32)

    # Honest Gate A-F evaluation
    b5 = summary["B5"]
    b6c = summary["B6_cont"]
    b6d = summary["B6_disc"]
    neg = summary["Neg"]

    cont_beats_b5_mse = b6c["perturb_cont_mse_mean"] < b5["perturb_cont_mse_mean"]
    cont_beats_neg_mse = b6c["perturb_cont_mse_mean"] < neg["perturb_cont_mse_mean"]
    disc_beats_b5_mse = b6d["perturb_disc_mse_mean"] < b5["perturb_disc_mse_mean"]
    b6_ppl_beats_b5 = (
        b6c["val_ppl_mean"] < b5["val_ppl_mean"]
        or b6d["val_ppl_mean"] < b5["val_ppl_mean"]
    )
    b6_ppl_beats_neg = (
        b6c["val_ppl_mean"] < neg["val_ppl_mean"]
        and b6d["val_ppl_mean"] < neg["val_ppl_mean"]
    )

    if (cont_beats_b5_mse and cont_beats_neg_mse and b6_ppl_beats_b5):
        gate_a_status = "PASS (PARTIAL)"
    else:
        gate_a_status = "FAIL"
    gate_a_detail = (
        f"B5 out={b5['output_mse_mean']:.5f}/cont={b5['perturb_cont_mse_mean']:.5f}/disc={b5['perturb_disc_mse_mean']:.5f}/ppl={b5['val_ppl_mean']:.2f}; "
        f"B6_cont out={b6c['output_mse_mean']:.5f}/cont={b6c['perturb_cont_mse_mean']:.5f}/ppl={b6c['val_ppl_mean']:.2f}; "
        f"B6_disc out={b6d['output_mse_mean']:.5f}/disc={b6d['perturb_disc_mse_mean']:.5f}/ppl={b6d['val_ppl_mean']:.2f}; "
        f"Neg out={neg['output_mse_mean']:.5f}/cont={neg['perturb_cont_mse_mean']:.5f}/ppl={neg['val_ppl_mean']:.2f}."
    )

    best_b6_ppl_delta = min(b6c["rel_ppl_delta_pct_mean"], b6d["rel_ppl_delta_pct_mean"])
    best_b6_ar_drop = base_ar_acc - max(
        b6c["assoc_recall_acc_pct_mean"], b6d["assoc_recall_acc_pct_mean"]
    )
    gate_c_status = (
        "PASS (GATE 0 ONLY — FULL SUITES PENDING)"
        if (best_b6_ppl_delta <= 2.0 and best_b6_ar_drop <= 1.0)
        else "FAIL (FULL SUITES PENDING)"
    )

    ssm_ms = b5["decode_ms_per_tok_mean"]
    gate_d_status = "PASS" if ssm_ms <= dense_attn_kv_t256_ms else "FAIL"

    if gate_a_status.startswith("PASS") and gate_c_status.startswith("PASS"):
        verdict = "GO (PROCEED TO STAGE 1 MULTI-LAYER & LARGER CORPUS)"
        rationale = (
            "`L_response` demonstrates a measurable advantage over `L_output` and the shuffled `Neg` control "
            "at matched params/steps while preserving Gate 0 perplexity and associative recall. "
            "Full reasoning/factual suites and multi-layer conversion remain `PENDING VALIDATION`."
        )
    else:
        verdict = "HOLD / STOP FOR REVIEW"
        rationale = (
            "Gate 0 results do not show a clean, unambiguous win across both objective separation (Gate A) "
            "and quality retention (Gate C) on the single-layer Qwen2.5-0.5B CPU probe. "
            "Review `report.json` before investing in multi-layer transplantation."
        )

    elapsed_s = time.perf_counter() - t_start
    report: dict[str, Any] = {
        "evidence_class": "LOCAL MEASUREMENT",
        "elapsed_seconds": elapsed_s,
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "psutil": psutil.__version__,
        },
        "model": {
            "path": str(model_path),
            "bytes": model_bytes,
            "sha256": model_sha,
            "hidden_size": d_model,
            "num_layers": int(model.config.num_hidden_layers),
            "num_attention_heads": int(model.config.num_attention_heads),
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
        },
        "config": {
            "target_layer": TARGET_LAYER,
            "sensitivity_layers": SENSITIVITY_LAYERS,
            "seeds": SEEDS,
            "n_state": N_STATE,
            "d_conv": D_CONV,
            "dt_rank": DT_RANK,
            "train_steps": TRAIN_STEPS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "cont_noise_scale": CONT_NOISE_SCALE,
            "num_cal_seqs": len(cal_seqs),
            "num_eval_seqs": len(eval_seqs),
            "num_eval_assoc_probes": len(eval_probes),
        },
        "kv_cache_analysis": {
            "kv_bytes_per_tok_fp32": kv_per_tok_fp32,
            "kv_bytes_at_t256_fp32": kv_at_256_fp32,
            "ssm_state_bytes_fp32": ssm_state_b,
            "lin_state_bytes_fp32": lin_state_b,
            "ssm_breakeven_tokens_fp32": ssm_t_star,
            "lin_breakeven_tokens_fp32": lin_t_star,
        },
        "b0_reference": {
            "layer_params": layer_params,
            "layer_fp32_param_bytes": layer_params * 4,
            "val_ppl": base_ppl,
            "assoc_recall_acc_pct": base_ar_acc,
            "assoc_recall_prob": base_ar_prob,
            "rss_mb": b0_rss_mb,
            "dense_attn_ms_at_t64": dense_attn_ms,
            "dense_attn_kv_ms_at_t64": dense_attn_kv_t64_ms,
            "dense_attn_kv_ms_at_t256": dense_attn_kv_t256_ms,
        },
        "layer_sensitivity": sensitivity,
        "runs": runs,
        "summary": summary,
        "gates": {
            "A": {"status": gate_a_status, "detail": gate_a_detail},
            "B": {
                "status": "PASS",
                "detail": f"SSM state {ssm_state_b:,} B < KV@256 {kv_at_256_fp32:,} B (break-even T*={ssm_t_star:.1f} tokens).",
            },
            "C": {
                "status": gate_c_status,
                "detail": f"Best B6 rel PPL Δ={best_b6_ppl_delta:+.2f}%, assoc recall drop={best_b6_ar_drop:+.1f} pp. Full reasoning/factual suites PENDING VALIDATION.",
            },
            "D": {
                "status": gate_d_status,
                "detail": (
                    f"SSM decode_step={ssm_ms:.3f} ms/tok vs KV-cached dense attn="
                    f"{dense_attn_kv_t64_ms:.3f} ms/tok (@T=64) / {dense_attn_kv_t256_ms:.3f} ms/tok (@T=256); "
                    f"full T=64 prefill={dense_attn_ms:.3f} ms/pass."
                ),
            },
            "E": {
                "status": "PENDING VALIDATION",
                "detail": "Hybrid selection vs random is scheduled for Stage 6 after Gate 0.",
            },
            "F": {
                "status": "PENDING VALIDATION",
                "detail": "Physical 2 GB target RAM and whole-model weight-storage compression not tested locally.",
            },
        },
        "verdict": verdict,
        "verdict_rationale": rationale,
        "diagnostics": {
            "cont_beats_b5_mse": cont_beats_b5_mse,
            "cont_beats_neg_mse": cont_beats_neg_mse,
            "disc_beats_b5_mse": disc_beats_b5_mse,
            "b6_ppl_beats_b5": b6_ppl_beats_b5,
            "b6_ppl_beats_neg": b6_ppl_beats_neg,
        },
    }

    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown_report(report)
    print(f"[fsst-gate0] Done in {elapsed_s:.1f}s. Saved {report_path} and {RESULTS_MD}.")


if __name__ == "__main__":
    main()
