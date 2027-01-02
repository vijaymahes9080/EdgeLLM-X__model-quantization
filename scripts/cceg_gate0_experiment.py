"""CCEG Gate 0 experiment on local Qwen2.5-0.5B (CPU-only, offline, training-free).

Evaluates:
- Gate 1: exact disjoint SwiGLU FFN full reconstruction error (FP32)
- Active-fraction sweep: {1.0, 0.75, 0.50, 0.25} across all 24 layers
- Methods:
  - B0: dense reference
  - B3: random mask
  - Global-Freq: prompt-agnostic top experts from a separate calibration split
  - B8: static prompt-only context-compiled graph (zero mid-gen transitions)
  - B9: causal segment-refreshing graph (Stepped MoE-style, refresh every 8 tokens)
  - B5-Oracle: per-token oracle (diagnostic upper bound only)

Outputs:
- research/cceg_gate0_run/report.json
- research/cceg_gate0_results.md
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cceg import (
    ActivationDemandProfiler,
    ContextGraphCompiler,
    ExpertGraph,
    ExpertPartitioner,
    GraphExecutor,
    validate_full_reconstruction,
)

MODEL_DIR = REPO_ROOT / "models" / "qwen2.5-0.5b"
OUT_DIR = REPO_ROOT / "research" / "cceg_gate0_run"
REPORT_JSON = OUT_DIR / "report.json"
REPORT_MD = REPO_ROOT / "research" / "cceg_gate0_results.md"

ACTIVE_FRACTIONS: tuple[float, ...] = (1.0, 0.75, 0.50, 0.25)
NUM_EXPERTS = 16  # divides intermediate_size=4864 evenly: 304 channels/expert
SEGMENT_SIZE = 8
MAX_CONT_TOKENS = 48
RANDOM_SEED = 42

# Separate calibration split for Global-Freq (disjoint from all evaluation prompts)
CALIBRATION_PROMPTS: list[str] = [
    "In computer science, hash tables provide average constant-time lookup by mapping keys to bucket indices using a hash function.",
    "Photosynthesis converts solar energy into chemical energy inside chloroplasts, producing oxygen and glucose from water and carbon dioxide.",
    "The Mediterranean climate features mild, wet winters and warm, dry summers, shaping agriculture and ecosystems across coastal regions.",
]

# Diverse evaluation prompts: each split into (prompt_prefix, continuation_text)
EVAL_PROMPTS: dict[str, tuple[str, str]] = {
    "coding": (
        "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n",
        "    result = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            result.append(left[i])\n            i += 1\n        else:\n            result.append(right[j])\n            j += 1\n    result.extend(left[i:])\n    result.extend(right[j:])\n    return result\n",
    ),
    "reasoning": (
        "A train leaves Station A at 9:00 AM traveling east at 60 km/h. Another train leaves Station B, 300 km east of Station A, at 10:00 AM traveling west at 90 km/h. Let us solve when they meet step by step.",
        " By 10:00 AM, the first train has traveled 60 km, leaving 240 km between them. Their combined closing speed is 60 + 90 = 150 km/h. Therefore they meet in 240 / 150 = 1.6 hours, which is 1 hour 36 minutes after 10:00 AM, at 11:36 AM.",
    ),
    "multilingual_tamil": (
        "தமிழ் மொழி உலகின் மிகவும் பழமையான செம்மொழிகளில் ஒன்றாகும். அதன் இலக்கியம் மற்றும் இலக்கணம் பல ஆயிரம் ஆண்டுகளாக",
        " தொடர்ந்து வளர்ந்து வந்துள்ளன. திருக்குறள், சிலப்பதிகாரம் போன்ற நூல்கள் மனித வாழ்வின் அறநெறிகளையும் பண்பாட்டையும் மிகத் தெளிவாக எடுத்துரைக்கின்றன.",
    ),
    "multilingual_french": (
        "La physique quantique décrit le comportement de la matière et de la lumière à l'échelle atomique et subatomique, où les lois classiques",
        " ne suffisent plus pour expliquer les observations expérimentales. Le principe de superposition et l'intrication quantique sont deux phénomènes fondamentaux de cette théorie moderne.",
    ),
    "rare_knowledge": (
        "The Antikythera mechanism, discovered in a shipwreck off the Greek island of Antikythera in 1901, is an ancient analog computer built around the second century BCE.",
        " Using a complex system of bronze gears, it predicted astronomical positions, solar and lunar eclipses, and the four-year cycle of the ancient Olympic Games with remarkable mechanical precision.",
    ),
    "abrupt_topic_switch": (
        "PostgreSQL uses Multi-Version Concurrency Control (MVCC) to allow readers and writers to operate concurrently without blocking each other using transaction snapshots and tuple visibility headers.",
        " Meanwhile, on a sunny afternoon in Kyoto, a pastry chef carefully folded matcha powder into whipped cream while listening to gentle jazz vinyl records beside the blooming cherry trees.",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def collect_layer_input_scores(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    profiler: ActivationDemandProfiler,
    down_col_norms: dict[int, torch.Tensor],
    *,
    start_pos: int = 0,
    end_pos: int | None = None,
) -> dict[int, torch.Tensor]:
    """Run one dense forward pass and score each layer's FFN channels on [start_pos:end_pos]."""
    scores: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_idx: int, mlp: Any):
        def hook(_module: Any, args: tuple[Any, ...], _output: Any) -> None:
            x = args[0]
            hi = x.shape[1] if end_pos is None else min(end_pos, x.shape[1])
            lo = min(start_pos, hi)
            if hi > lo:
                x_slice = x[:, lo:hi, :]
                scores[layer_idx] = profiler.score_channels(
                    x_slice,
                    mlp.gate_proj.weight,
                    mlp.up_proj.weight,
                    mlp.down_proj.weight,
                    down_col_norms=down_col_norms[layer_idx],
                )

        return hook

    for l_idx, layer in enumerate(model.model.layers):
        handles.append(layer.mlp.register_forward_hook(make_hook(l_idx, layer.mlp)))

    try:
        with torch.no_grad():
            _ = model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return scores


def eval_loss_and_kl(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    target_ids: torch.Tensor,
    prompt_len: int,
) -> tuple[float, float, int]:
    """Compute continuation NLL sum, KL(P_ref || P_cur) sum, and token count."""
    # Shift by 1 for next-token prediction; continuation targets are indices [prompt_len, seq_len)
    # Predicted by logits at positions [prompt_len - 1, seq_len - 1)
    pred_logits = logits[:, prompt_len - 1 : -1, :].float()
    ref_pred = ref_logits[:, prompt_len - 1 : -1, :].float()
    targets = target_ids[:, prompt_len:]

    n_tok = int(targets.numel())
    nll_sum = float(
        F.cross_entropy(
            pred_logits.reshape(-1, pred_logits.size(-1)),
            targets.reshape(-1),
            reduction="sum",
        ).item()
    )
    log_p_ref = F.log_softmax(ref_pred, dim=-1)
    p_ref = log_p_ref.exp()
    log_p_cur = F.log_softmax(pred_logits, dim=-1)
    kl_sum = float((p_ref * (log_p_ref - log_p_cur)).sum(dim=-1).sum().item())
    return nll_sum, kl_sum, n_tok


def _graph_mask_1d(graph: ExpertGraph, layer_idx: int, inter_size: int) -> torch.Tensor:
    mask = torch.zeros(inter_size, dtype=torch.float32)
    ch = graph.active_channels(layer_idx)
    if ch:
        mask[list(ch)] = 1.0
    return mask


def run_static_masked_forward(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    graph: ExpertGraph,
) -> torch.Tensor:
    """Execute full sequence with a fixed ExpertGraph applied to every layer."""
    originals: list[tuple[Any, Any]] = []
    try:
        for l_idx, layer in enumerate(model.model.layers):
            mlp = layer.mlp
            originals.append((mlp, mlp.forward))
            inter_size = mlp.gate_proj.weight.shape[0]
            mask = _graph_mask_1d(graph, l_idx, inter_size).view(1, 1, -1)

            def make_fwd(m: Any, mask_t: torch.Tensor):
                def wrapped(x: torch.Tensor) -> torch.Tensor:
                    h = F.silu(F.linear(x, m.gate_proj.weight)) * F.linear(x, m.up_proj.weight)
                    return F.linear(h * mask_t.to(dtype=h.dtype, device=h.device), m.down_proj.weight)

                return wrapped

            mlp.forward = make_fwd(mlp, mask)

        with torch.no_grad():
            return model(input_ids=input_ids, use_cache=False).logits
    finally:
        for mlp, orig in originals:
            mlp.forward = orig


def run_segment_b9_forward(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    prompt_len: int,
    prompt_scores: dict[int, torch.Tensor],
    compiler: ContextGraphCompiler,
    active_fraction: float,
    segment_size: int,
    profiler: ActivationDemandProfiler,
    down_col_norms: dict[int, torch.Tensor],
    request_id: str,
) -> tuple[torch.Tensor, int, int, int]:
    """Causal segment-refreshing B9 (Stepped MoE-style).

    - Segment 0 covers continuation tokens [prompt_len, min(T, prompt_len + S)),
      using ONLY prompt_scores collected strictly from [:prompt_len].
    - Segment s > 0 covers [prompt_len + s*S, min(T, prompt_len + (s+1)*S)),
      using activation scores from the immediately preceding segment
      [prompt_len + (s-1)*S, prompt_len + s*S).
    - Zero future-token leakage.
    """
    seq_len = int(input_ids.shape[1])
    n_layers = len(model.model.layers)
    inter_size = model.config.intermediate_size
    executor = GraphExecutor()
    seg_graphs: list[tuple[int, int, ExpertGraph]] = []

    n_cont = seq_len - prompt_len
    n_segs = max(1, math.ceil(n_cont / segment_size))
    current_scores = prompt_scores
    total_transitions = 0
    total_changed_slots = 0

    for s_idx in range(n_segs):
        lo = prompt_len + s_idx * segment_size
        hi = min(seq_len, lo + segment_size)
        g = compiler.compile_segment_b9(
            current_scores,
            active_fraction=active_fraction,
            segment_idx=s_idx,
            source_end_pos=lo,
        )
        changed = executor.transition(request_id, g)
        if s_idx > 0 and changed > 0:
            total_transitions += 1
            total_changed_slots += changed
        seg_graphs.append((lo, hi, g))

        if s_idx + 1 < n_segs:
            next_scores: dict[int, torch.Tensor] = {}
            # Build vectorized [1, hi, I] mask from causal segments compiled so far
            layer_masks: dict[int, torch.Tensor] = {}
            for l_idx in range(n_layers):
                m_t = torch.empty((1, hi, inter_size), dtype=torch.float32)
                m_t[0, :prompt_len, :] = _graph_mask_1d(seg_graphs[0][2], l_idx, inter_size)
                for g_lo, g_hi, gr in seg_graphs:
                    m_t[0, g_lo:g_hi, :] = _graph_mask_1d(gr, l_idx, inter_size)
                layer_masks[l_idx] = m_t

            originals: list[tuple[Any, Any]] = []
            try:
                for l_idx, layer in enumerate(model.model.layers):
                    mlp = layer.mlp
                    originals.append((mlp, mlp.forward))
                    m_t = layer_masks[l_idx]

                    def make_cap_fwd(li: int, m: Any, mask_t: torch.Tensor):
                        def wrapped(x: torch.Tensor) -> torch.Tensor:
                            h = F.silu(F.linear(x, m.gate_proj.weight)) * F.linear(
                                x, m.up_proj.weight
                            )
                            # Score only the just-finished segment [lo:hi]
                            mean_abs = h[:, lo:hi, :].detach().float().abs().mean(dim=(0, 1)).cpu()
                            next_scores[li] = mean_abs * down_col_norms[li]
                            return F.linear(
                                h * mask_t.to(dtype=h.dtype, device=h.device), m.down_proj.weight
                            )

                        return wrapped

                    mlp.forward = make_cap_fwd(l_idx, mlp, m_t)
                with torch.no_grad():
                    _ = model(input_ids=input_ids[:, :hi], use_cache=False)
            finally:
                for mlp, orig in originals:
                    mlp.forward = orig
            current_scores = next_scores

    total_loaded_bytes = executor.request_stats(request_id)["bytes_loaded"]

    # Final full-sequence pass with each continuation token using its exact causal segment mask
    layer_masks_full: dict[int, torch.Tensor] = {}
    for l_idx in range(n_layers):
        m_t = torch.empty((1, seq_len, inter_size), dtype=torch.float32)
        m_t[0, :prompt_len, :] = _graph_mask_1d(seg_graphs[0][2], l_idx, inter_size)
        for g_lo, g_hi, gr in seg_graphs:
            m_t[0, g_lo:g_hi, :] = _graph_mask_1d(gr, l_idx, inter_size)
        layer_masks_full[l_idx] = m_t

    originals = []
    try:
        for l_idx, layer in enumerate(model.model.layers):
            mlp = layer.mlp
            originals.append((mlp, mlp.forward))
            m_t = layer_masks_full[l_idx]

            def make_final_fwd(m: Any, mask_t: torch.Tensor):
                def wrapped(x: torch.Tensor) -> torch.Tensor:
                    h = F.silu(F.linear(x, m.gate_proj.weight)) * F.linear(x, m.up_proj.weight)
                    return F.linear(h * mask_t.to(dtype=h.dtype, device=h.device), m.down_proj.weight)

                return wrapped

            mlp.forward = make_final_fwd(mlp, m_t)

        with torch.no_grad():
            logits = model(input_ids=input_ids, use_cache=False).logits
    finally:
        for mlp, orig in originals:
            mlp.forward = orig

    return logits, total_transitions, total_changed_slots, total_loaded_bytes


def run_oracle_b5_forward(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    prompt_len: int,
    partitions: dict[int, Any],
    active_fraction: float,
    down_col_norms: dict[int, torch.Tensor],
) -> tuple[torch.Tensor, int, int, int]:
    """Diagnostic-only per-token oracle (B5-Oracle).

    For each continuation token t, selects top-k experts using token t's OWN
    dense SwiGLU output contribution norm at that layer. Prompt tokens stay dense.
    """
    seq_len = int(input_ids.shape[1])
    n_cont = seq_len - prompt_len
    total_changed_slots = 0
    total_loaded_bytes = 0
    total_transitions = 0
    originals: list[tuple[Any, Any]] = []

    try:
        for l_idx, layer in enumerate(model.model.layers):
            mlp = layer.mlp
            originals.append((mlp, mlp.forward))
            part = partitions[l_idx]
            k = max(1, min(part.num_experts, int(round(part.num_experts * active_fraction))))
            d_norm = down_col_norms[l_idx]

            def make_oracle_fwd(p: Any, k_keep: int, dn: torch.Tensor, m: Any):
                def wrapped(x: torch.Tensor) -> torch.Tensor:
                    nonlocal total_changed_slots, total_loaded_bytes, total_transitions
                    # x shape: [1, T, D]
                    g_out = F.silu(F.linear(x, m.gate_proj.weight))
                    u_out = F.linear(x, m.up_proj.weight)
                    h = g_out * u_out  # [1, T, I]

                    # Compute per-token, per-expert contribution score
                    if k_keep < p.num_experts:
                        T = h.shape[1]
                        contrib = h.abs() * dn.view(1, 1, -1)  # [1, T, I]
                        mask = torch.ones((1, T, p.intermediate_size), dtype=h.dtype, device=h.device)
                        prev_set: set[int] | None = None
                        for t in range(prompt_len, T):
                            tok_scores = contrib[0, t]
                            e_scores = torch.empty(p.num_experts, dtype=torch.float32)
                            for e_idx, grp in enumerate(p.expert_indices):
                                e_scores[e_idx] = tok_scores[list(grp)].mean()
                            top_e = torch.topk(e_scores, k=k_keep, largest=True).indices.tolist()
                            top_set = set(int(i) for i in top_e)
                            if prev_set is not None:
                                added = top_set - prev_set
                                if added:
                                    total_changed_slots += len(added)
                                    total_loaded_bytes += sum(p.expert_bytes[i] for i in added)
                            prev_set = top_set
                            drop_ch: list[int] = []
                            for e_idx, grp in enumerate(p.expert_indices):
                                if e_idx not in top_set:
                                    drop_ch.extend(grp)
                            if drop_ch:
                                mask[0, t, drop_ch] = 0.0
                        h = h * mask
                    return F.linear(h, m.down_proj.weight)

                return wrapped

            mlp.forward = make_oracle_fwd(part, k, d_norm, mlp)

        with torch.no_grad():
            logits = model(input_ids=input_ids, use_cache=False).logits
    finally:
        for mlp, orig in originals:
            mlp.forward = orig

    # Per-token oracle transitions once per continuation token whenever any layer changes
    if active_fraction < 1.0 and n_cont > 1:
        total_transitions = n_cont - 1

    return logits, total_transitions, total_changed_slots, total_loaded_bytes


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(RANDOM_SEED)

    model_path = MODEL_DIR / "model.safetensors"
    assert model_path.exists(), f"Missing local checkpoint: {model_path}"
    ckpt_bytes = model_path.stat().st_size
    ckpt_sha = sha256_file(model_path)

    print(f"[CCEG Gate 0] Loading local Qwen2.5-0.5B from {MODEL_DIR} (CPU, FP32 compute)...")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        dtype=torch.float32,
    )
    model.eval()
    peak_rss = get_rss_mb()

    n_layers = len(model.model.layers)
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    # Canonical BF16 checkpoint bytes for SwiGLU FFNs across all 24 layers
    stored_ffn_bytes_bf16 = n_layers * (3 * hidden_size * intermediate_size * 2)

    print(
        f"[CCEG Gate 0] Loaded: {n_layers} layers, hidden={hidden_size}, "
        f"intermediate={intermediate_size}, RSS={peak_rss:.1f} MB"
    )

    profiler = ActivationDemandProfiler()
    partitioner = ExpertPartitioner()
    down_col_norms: dict[int, torch.Tensor] = {}
    for l_idx, layer in enumerate(model.model.layers):
        down_col_norms[l_idx] = layer.mlp.down_proj.weight.detach().float().norm(dim=0).cpu()

    # Step 1: Collect calibration scores (disjoint split) for Global-Freq & partitioning
    print("[CCEG Gate 0] Profiling calibration split for Global-Freq...")
    calib_scores: dict[int, torch.Tensor] = {
        l: torch.zeros(intermediate_size, dtype=torch.float32) for l in range(n_layers)
    }
    for text in CALIBRATION_PROMPTS:
        ids = tokenizer(text, return_tensors="pt")["input_ids"]
        sc = collect_layer_input_scores(model, ids, profiler, down_col_norms)
        for l_idx in range(n_layers):
            calib_scores[l_idx] += sc[l_idx] / float(len(CALIBRATION_PROMPTS))

    # Build disjoint SwiGLU partitions (16 experts/layer, 304 channels/expert)
    partitions = {}
    for l_idx, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        partitions[l_idx] = partitioner.partition(
            layer_idx=l_idx,
            gate_weight=mlp.gate_proj.weight,
            up_weight=mlp.up_proj.weight,
            down_weight=mlp.down_proj.weight,
            num_experts=NUM_EXPERTS,
            strategy="activation_contrib",
            activation_scores=calib_scores[l_idx],
            seed=RANDOM_SEED,
        )

    # Gate 1: exact full-reconstruction validation on layers 0, 12, 23
    print("[CCEG Gate 0] Running Gate 1 exact SwiGLU reconstruction check...")
    gate1_checks = []
    probe_x = torch.randn(1, 8, hidden_size, generator=torch.Generator().manual_seed(123))
    for l_idx in (0, 12, n_layers - 1):
        mlp = model.model.layers[l_idx].mlp
        rep = validate_full_reconstruction(
            mlp.gate_proj.weight,
            mlp.up_proj.weight,
            mlp.down_proj.weight,
            probe_x,
            partitions[l_idx],
            atol=1e-5,
        )
        gate1_checks.append(
            {
                "layer_idx": rep.layer_idx,
                "num_experts": rep.num_experts,
                "intermediate_size": rep.intermediate_size,
                "max_abs_err": rep.max_abs_err,
                "rel_err": rep.rel_err,
                "atol": rep.atol,
                "passed": rep.passed,
            }
        )
    gate1_pass = all(c["passed"] for c in gate1_checks)
    print(
        f"[CCEG Gate 1] {'PASS' if gate1_pass else 'FAIL'} | "
        f"max_abs_err={max(c['max_abs_err'] for c in gate1_checks):.2e}"
    )

    compiler = ContextGraphCompiler(partitions)

    # Tokenize eval prompts cleanly into prompt_ids and full_ids
    eval_data: dict[str, dict[str, Any]] = {}
    print("[CCEG Gate 0] Collecting B0 reference logits and causal prompt-only scores...")
    b0_nll_sum = 0.0
    b0_tok_count = 0
    b0_t0 = time.perf_counter()

    for cat, (prompt_text, cont_text) in EVAL_PROMPTS.items():
        p_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
        c_ids = tokenizer(cont_text, add_special_tokens=False, return_tensors="pt")["input_ids"][
            :, :MAX_CONT_TOKENS
        ]
        full_ids = torch.cat([p_ids, c_ids], dim=1)
        prompt_len = int(p_ids.shape[1])

        # Strictly causal prompt-only scores for B8 and B9 seg 0
        prompt_scores = collect_layer_input_scores(
            model, p_ids, profiler, down_col_norms, start_pos=0, end_pos=prompt_len
        )
        with torch.no_grad():
            ref_logits = model(input_ids=full_ids, use_cache=False).logits
        nll_s, _, n_tok = eval_loss_and_kl(ref_logits, ref_logits, full_ids, prompt_len)
        b0_nll_sum += nll_s
        b0_tok_count += n_tok
        eval_data[cat] = {
            "full_ids": full_ids,
            "prompt_len": prompt_len,
            "cont_len": n_tok,
            "prompt_scores": prompt_scores,
            "ref_logits": ref_logits,
            "b0_ppl": math.exp(nll_s / max(1, n_tok)),
        }

    b0_latency_ms = (time.perf_counter() - b0_t0) * 1000.0
    b0_ppl = math.exp(b0_nll_sum / max(1, b0_tok_count))
    peak_rss = max(peak_rss, get_rss_mb())
    print(f"[CCEG Gate 0] B0 ref PPL={b0_ppl:.4f} over {b0_tok_count} cont tokens ({b0_latency_ms:.0f} ms)")

    # Helper to compute BF16 resident bytes (since checkpoint is BF16)
    def bf16_resident(active_frac: float) -> int:
        k = max(1, min(NUM_EXPERTS, int(round(NUM_EXPERTS * active_frac))))
        return int(round(stored_ffn_bytes_bf16 * (k / NUM_EXPERTS)))

    # Note: partition.expert_bytes uses FP32 element_size=4; convert to BF16 by // 2
    fp32_to_bf16 = 0.5

    results: list[dict[str, Any]] = [
        {
            "method": "B0",
            "active_fraction": 1.0,
            "stored_bytes_bf16": stored_ffn_bytes_bf16,
            "resident_bytes_bf16": stored_ffn_bytes_bf16,
            "transitions_per_token": 0.0,
            "expert_churn_per_token": 0.0,
            "logical_read_mb_per_token": stored_ffn_bytes_bf16 / 1e6,
            "transition_read_mb_per_token": 0.0,
            "val_ppl": b0_ppl,
            "ppl_rel_delta_pct": 0.0,
            "kl_to_b0": 0.0,
            "peak_rss_mb": peak_rss,
            "latency_ms": b0_latency_ms,
            "diagnostic_only": False,
            "per_category": {
                cat: {"ppl": d["b0_ppl"], "kl": 0.0} for cat, d in eval_data.items()
            },
        }
    ]

    # Sweep active fractions < 1.0 across B3, Global-Freq, B8, B9, B5-Oracle
    for frac in ACTIVE_FRACTIONS:
        if frac >= 1.0:
            continue
        res_bytes = bf16_resident(frac)

        for method in ("B3", "Global-Freq", "B8", "B9", "B5-Oracle"):
            t0 = time.perf_counter()
            nll_total = 0.0
            kl_total = 0.0
            tok_total = 0
            trans_total = 0
            churn_total = 0
            loaded_bytes_bf16_total = 0.0
            per_cat: dict[str, dict[str, float]] = {}

            for cat, d in eval_data.items():
                full_ids = d["full_ids"]
                prompt_len = d["prompt_len"]
                ref_logits = d["ref_logits"]

                if method == "B3":
                    g = compiler.compile_static(mode="B3", active_fraction=frac, seed=RANDOM_SEED)
                    logits = run_static_masked_forward(model, full_ids, g)
                    tr, ch, lb = 0, 0, 0
                elif method == "Global-Freq":
                    g = compiler.compile_static(
                        mode="Global-Freq", active_fraction=frac, layer_scores=calib_scores
                    )
                    logits = run_static_masked_forward(model, full_ids, g)
                    tr, ch, lb = 0, 0, 0
                elif method == "B8":
                    g = compiler.compile_prompt_b8(
                        d["prompt_scores"], active_fraction=frac, prompt_len=prompt_len
                    )
                    logits = run_static_masked_forward(model, full_ids, g)
                    tr, ch, lb = 0, 0, 0
                elif method == "B9":
                    logits, tr, ch, lb = run_segment_b9_forward(
                        model=model,
                        input_ids=full_ids,
                        prompt_len=prompt_len,
                        prompt_scores=d["prompt_scores"],
                        compiler=compiler,
                        active_fraction=frac,
                        segment_size=SEGMENT_SIZE,
                        profiler=profiler,
                        down_col_norms=down_col_norms,
                        request_id=f"{cat}_{frac}",
                    )
                else:  # B5-Oracle
                    logits, tr, ch, lb = run_oracle_b5_forward(
                        model=model,
                        input_ids=full_ids,
                        prompt_len=prompt_len,
                        partitions=partitions,
                        active_fraction=frac,
                        down_col_norms=down_col_norms,
                    )

                nll_s, kl_s, n_tok = eval_loss_and_kl(logits, ref_logits, full_ids, prompt_len)
                nll_total += nll_s
                kl_total += kl_s
                tok_total += n_tok
                trans_total += tr
                churn_total += ch
                loaded_bytes_bf16_total += lb * fp32_to_bf16
                per_cat[cat] = {
                    "ppl": math.exp(nll_s / max(1, n_tok)),
                    "kl": kl_s / max(1, n_tok),
                    "transitions": tr,
                    "changed_slots": ch,
                }

            lat_ms = (time.perf_counter() - t0) * 1000.0
            peak_rss = max(peak_rss, get_rss_mb())
            ppl = math.exp(nll_total / max(1, tok_total))
            rel_delta_pct = 100.0 * (ppl - b0_ppl) / max(b0_ppl, 1e-12)
            kl_mean = kl_total / max(1, tok_total)
            trans_per_tok = trans_total / max(1, tok_total)
            churn_per_tok = churn_total / max(1, tok_total)
            trans_read_mb = (loaded_bytes_bf16_total / max(1, tok_total)) / 1e6
            logical_read_mb = (res_bytes / 1e6) + trans_read_mb

            row = {
                "method": method,
                "active_fraction": frac,
                "stored_bytes_bf16": stored_ffn_bytes_bf16,
                "resident_bytes_bf16": res_bytes,
                "transitions_per_token": trans_per_tok,
                "expert_churn_per_token": churn_per_tok,
                "logical_read_mb_per_token": logical_read_mb,
                "transition_read_mb_per_token": trans_read_mb,
                "val_ppl": ppl,
                "ppl_rel_delta_pct": rel_delta_pct,
                "kl_to_b0": kl_mean,
                "peak_rss_mb": peak_rss,
                "latency_ms": lat_ms,
                "diagnostic_only": (method == "B5-Oracle"),
                "per_category": per_cat,
            }
            results.append(row)
            print(
                f"  f={frac:.2f} | {method:<11s} | PPL={ppl:8.2f} ({rel_delta_pct:+7.1f}%) | "
                f"KL={kl_mean:.4f} | tr/tok={trans_per_tok:.3f} | "
                f"read={logical_read_mb:.1f} MB/tok | {lat_ms:.0f} ms"
            )

    # Gate evaluations
    def find_row(method: str, frac: float) -> dict[str, Any]:
        for r in results:
            if r["method"] == method and abs(r["active_fraction"] - frac) < 1e-6:
                return r
        raise KeyError((method, frac))

    b8_beats_b3 = all(
        find_row("B8", f)["val_ppl"] < find_row("B3", f)["val_ppl"] for f in (0.75, 0.50, 0.25)
    )
    b8_beats_gf = all(
        find_row("B8", f)["val_ppl"] < find_row("Global-Freq", f)["val_ppl"]
        for f in (0.75, 0.50, 0.25)
    )
    b8_beats_gf_kl = all(
        find_row("B8", f)["kl_to_b0"] < find_row("Global-Freq", f)["kl_to_b0"]
        for f in (0.75, 0.50, 0.25)
    )
    oracle_75_ppl_ok = find_row("B5-Oracle", 0.75)["ppl_rel_delta_pct"] <= 2.0
    best_b8_ppl_ok = any(
        find_row("B8", f)["ppl_rel_delta_pct"] <= 2.0 for f in (0.75, 0.50, 0.25)
    )
    read_red_50 = 1.0 - (
        find_row("B8", 0.50)["logical_read_mb_per_token"] / (stored_ffn_bytes_bf16 / 1e6)
    )

    # Determine honest stop/go verdict
    if not gate1_pass:
        verdict = "STOP — Gate 1 reconstruction failed."
    elif not best_b8_ppl_ok and not oracle_75_ppl_ok:
        verdict = (
            "STOP — Post-hoc training-free SwiGLU channel dropping fails Gate 5 "
            "(>2% PPL degradation even at B5-Oracle 75% active)."
        )
    elif not (b8_beats_gf or b8_beats_gf_kl):
        verdict = (
            "STOP / PIVOT — B8 (prompt-only static graph) does NOT consistently beat "
            "Global-Freq; prompt-level pinning shows insufficient distinct gain over a "
            "prompt-agnostic static mask on frozen Qwen2.5-0.5B."
        )
    elif best_b8_ppl_ok and b8_beats_b3 and b8_beats_gf:
        verdict = (
            "GO (Gate 0 passed) — B8 beats B3 and Global-Freq within 2% PPL budget."
        )
    else:
        verdict = (
            "CONDITIONAL STOP (Training-Free CCEG-A) — B8 shows structural signal vs B3 "
            "but does not clear quality/novelty gates without training/adaptation."
        )

    gates = {
        "Gate_1_Correctness": "PASS" if gate1_pass else "FAIL",
        "Gate_2_B8_vs_B3": "PASS" if b8_beats_b3 else "FAIL",
        "Gate_3_B8_vs_GlobalFreq": "PASS" if b8_beats_gf else "FAIL",
        "Gate_3_B8_vs_GlobalFreq_KL": "PASS" if b8_beats_gf_kl else "FAIL",
        "Gate_4_Storage_Read_Reduction": (
            f"PASS (theoretical {read_red_50*100:.1f}% logical read cut at f=0.50)"
            if read_red_50 >= 0.30
            else "FAIL"
        ),
        "Gate_5_Quality_PPL_2pct": "PASS" if best_b8_ppl_ok else "FAIL",
        "Gate_5_Reasoning_Factual_1pp": "PENDING VALIDATION",
        "Gate_6_Net_Latency_Win": "FAIL (CPU Python hook simulation; not fused sparse kernel)",
        "Gate_7_Physical_2GB_RAM": "PENDING VALIDATION",
        "Gate_8_Offline": "PASS",
    }

    payload = {
        "experiment": "CCEG Gate 0 (training-free, post-hoc SwiGLU expert graph probe)",
        "model": {
            "path": str(model_path),
            "checkpoint_bytes": ckpt_bytes,
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_dtype": "bfloat16",
            "compute_dtype": "float32",
            "num_layers": n_layers,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_experts_per_layer": NUM_EXPERTS,
            "channels_per_expert": intermediate_size // NUM_EXPERTS,
            "stored_ffn_bytes_bf16": stored_ffn_bytes_bf16,
        },
        "config": {
            "active_fractions": list(ACTIVE_FRACTIONS),
            "segment_size": SEGMENT_SIZE,
            "seed": RANDOM_SEED,
            "calibration_prompts": len(CALIBRATION_PROMPTS),
            "eval_categories": list(EVAL_PROMPTS.keys()),
            "total_continuation_tokens": b0_tok_count,
            "total_runtime_s": time.perf_counter() - t_start,
        },
        "gate1_reconstruction": gate1_checks,
        "results": results,
        "gates": gates,
        "verdict": verdict,
    }

    REPORT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown_report(payload)
    print(f"[CCEG Gate 0] Wrote {REPORT_JSON} and {REPORT_MD}")
    print(f"[CCEG Gate 0] Verdict: {verdict}")


def _write_markdown_report(payload: dict[str, Any]) -> None:
    m = payload["model"]
    c = payload["config"]
    lines = [
        "# EdgeLLM-X — CCEG Gate 0 Results (`Qwen2.5-0.5B`, CPU-only, Training-Free)",
        "",
        "**Branch:** `feat/cceg-gate0`  ",
        "**Evidence Class:** `LOCAL MEASUREMENT` (checkpoint integrity & metrics), `PENDING VALIDATION` (Gates 5 reasoning/factual & 7 physical 2 GB device).",
        "",
        "## 1. Setup (`VERIFIED FACT`)",
        f"- **Checkpoint:** `models/qwen2.5-0.5b/model.safetensors` (`{m['checkpoint_bytes']:,}` B, BF16, SHA-256 `{m['checkpoint_sha256']}`)",
        f"- **Compute dtype:** `{m['compute_dtype']}` (CPU-only, offline `local_files_only=True`, zero training)",
        f"- **Architecture:** {m['num_layers']} layers, `hidden_size={m['hidden_size']}`, `intermediate_size={m['intermediate_size']}`",
        f"- **Partitioning:** {m['num_experts_per_layer']} disjoint experts/layer ({m['channels_per_expert']} channels/expert, exact even split), strategy `activation_contrib` from disjoint calibration split ({c['calibration_prompts']} prompts)",
        f"- **Stored FFN bytes (BF16):** `{m['stored_ffn_bytes_bf16']:,}` B (`{m['stored_ffn_bytes_bf16']/1e6:.2f}` MB)",
        f"- **Evaluation split:** {len(c['eval_categories'])} categories ({', '.join(c['eval_categories'])}), `{c['total_continuation_tokens']}` held-out continuation tokens total",
        f"- **Segment refresh (`B9`):** every `{c['segment_size']}` continuation tokens (strictly causal)",
        f"- **Total runtime:** `{c['total_runtime_s']:.1f}` s",
        "",
        "## 2. Gate 1 — Exact Full-Expert SwiGLU Reconstruction (`LOCAL MEASUREMENT`)",
        "",
        "| Layer | Experts | Channels | `max_abs_err` (FP32) | `rel_err` | Tolerance | Status |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for g in payload["gate1_reconstruction"]:
        lines.append(
            f"| {g['layer_idx']} | {g['num_experts']} | {g['intermediate_size']} | "
            f"`{g['max_abs_err']:.3e}` | `{g['rel_err']:.3e}` | `{g['atol']:.1e}` | "
            f"{'PASS' if g['passed'] else 'FAIL'} |"
        )

    lines += [
        "",
        "## 3. Main Results Table (`LOCAL MEASUREMENT`)",
        "",
        "| Method | Active Frac | Stored Bytes (BF16) | Resident Bytes (BF16) | Transitions/tok | Logical Read (MB/tok) | Val PPL (rel Δ vs B0) | KL to B0 | Peak RSS (MB) | Latency (ms) | Role |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in payload["results"]:
        role = "diag" if r["diagnostic_only"] else ("ref" if r["method"] == "B0" else "eval")
        lines.append(
            f"| {r['method']} | `{r['active_fraction']:.2f}` | "
            f"`{r['stored_bytes_bf16']:,}` | `{r['resident_bytes_bf16']:,}` | "
            f"`{r['transitions_per_token']:.3f}` | `{r['logical_read_mb_per_token']:.2f}` | "
            f"`{r['val_ppl']:.2f}` (`{r['ppl_rel_delta_pct']:+.2f}%`) | "
            f"`{r['kl_to_b0']:.4f}` | `{r['peak_rss_mb']:.1f}` | `{r['latency_ms']:.0f}` | {role} |"
        )

    lines += [
        "",
        "> **Note on Logical Read (MB/tok):** Calculated in canonical BF16 checkpoint bytes as `(resident_active_ffn_bytes + transition_loaded_bytes) / 1e6`. `B5-Oracle` is a **diagnostic upper bound only** and is non-deployable because it peeks at each token's own dense SwiGLU activation.",
        "",
        "## 4. Per-Category PPL & KL at `active_fraction = 0.50` (`LOCAL MEASUREMENT`)",
        "",
        "| Category | B0 PPL | B3 PPL (KL) | Global-Freq PPL (KL) | B8 PPL (KL) | B9 PPL (KL) | B5-Oracle PPL (KL) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    by_mf = {(r["method"], round(r["active_fraction"], 2)): r for r in payload["results"]}
    b0_r = by_mf[("B0", 1.0)]
    for cat in c["eval_categories"]:
        def fmt(meth: str) -> str:
            d = by_mf[(meth, 0.50)]["per_category"][cat]
            return f"{d['ppl']:.1f} ({d['kl']:.3f})"
        lines.append(
            f"| {cat} | {b0_r['per_category'][cat]['ppl']:.1f} | "
            f"{fmt('B3')} | {fmt('Global-Freq')} | {fmt('B8')} | {fmt('B9')} | {fmt('B5-Oracle')} |"
        )

    lines += [
        "",
        "## 5. Gate 1–8 Evaluation",
        "",
        "| Gate | Status |",
        "|---|---|",
    ]
    for k, v in payload["gates"].items():
        lines.append(f"| `{k}` | {v} |")

    lines += [
        "",
        "## 6. Stop / Go Verdict",
        "",
        f"**{payload['verdict']}**",
        "",
    ]

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
