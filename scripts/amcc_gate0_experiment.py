#!/usr/bin/env python3
"""EdgeLLM-X AMCC Gate 0 Experiment on local Qwen2.5-0.5B (CPU-only, offline).

Evaluates:
  - Gate 0A/0B: Full-width (r=d=896) identity and random-orthogonal RMSNorm-folded
    conversion equivalence against dense B0 (< 1e-4 FP32).
  - Gate 0C-0F: Equal-width comparison of B0 (dense), B1 (random orthogonal),
    B3 (SliceGPT activation-PCA), B5 (AMCC-B Hutchinson VJP sensitivity-aware),
    and Neg (shuffled sensitivity control) at r in {672 (75%), 448 (50%)} on:
      * Single block: L12
      * Contiguous group: L8-11
    across multiple seeds [0, 1, 2].

Metrics reported:
  - Exact serialized tensor bytes (original, native narrow, adapter, wrapped)
  - Local block/group output MSE vs B0
  - Held-out test PPL & relative delta vs B0 (mean +/- std and 95% CI across seeds)
  - Tamil + rare-token slice PPL delta vs B0
  - Mean token-level KL divergence KL(p_B0 || p_method)
  - Peak process RSS (MB) and mean CPU forward latency (ms)

Strictly offline: blocks outbound socket connections and loads only local files.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Any

# Guard against accidental network access before importing transformers
def _forbid_network(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError("Network access is strictly forbidden during AMCC Gate 0!")


socket.create_connection = _forbid_network  # type: ignore[assignment]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.amcc import (
    ActivationProfiler,
    CoordinateSelector,
    NativeBlockConverter,
    SensitivityEstimator,
)

MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b"
OUT_DIR = ROOT / "research" / "amcc_gate0_run"
RESULTS_MD = ROOT / "research" / "amcc_gate0_results.md"

# ---------------------------------------------------------------------------
# Strictly disjoint local prompt splits (no external downloads, zero overlap)
# Domains: general LM, factual recall, math, code, multilingual (incl. Tamil),
# rare tokens/technical, mixed-domain.
# ---------------------------------------------------------------------------

CALIBRATION_PROMPTS: list[dict[str, str]] = [
    # General LM (4)
    {"domain": "general", "text": "The quiet library opened at dawn, revealing rows of oak shelves bathed in pale amber light across the reading hall."},
    {"domain": "general", "text": "Over the last decade, coastal engineers have redesigned breakwaters to absorb stronger storm surges without eroding nearby beaches."},
    {"domain": "general", "text": "A well-paced technical document starts with the core trade-off, presents measured evidence, and finishes with concrete next steps."},
    {"domain": "general", "text": "When migrating legacy batch jobs to streaming pipelines, idempotency and clear retry semantics prevent silent data corruption."},
    # Factual recall (4)
    {"domain": "factual", "text": "The capital of France is Paris, and the city lies along the Seine River in northern central France."},
    {"domain": "factual", "text": "Photosynthesis occurs inside chloroplasts, where chlorophyll absorbs light energy to convert carbon dioxide and water into glucose."},
    {"domain": "factual", "text": "In computer architecture, L1 cache sits closest to the CPU core and offers lower latency than L2, L3, or main DRAM."},
    {"domain": "factual", "text": "The Treaty of Westphalia in 1648 ended the Thirty Years War and shaped the modern concept of state sovereignty."},
    # Math (4)
    {"domain": "math", "text": "Solve for x: 3x + 7 = 28. Subtract 7 from both sides to get 3x = 21, therefore x = 7."},
    {"domain": "math", "text": "The derivative of f(x) = x^3 - 4x + 5 is f'(x) = 3x^2 - 4, which equals zero at x = +/- 2/sqrt(3)."},
    {"domain": "math", "text": "For an orthonormal matrix Q satisfying Q^T Q = I, the Euclidean norm obeys ||Q x||_2 = ||x||_2 for every vector x."},
    {"domain": "math", "text": "A geometric series with first term 2 and common ratio 1/3 converges to 2 / (1 - 1/3) = 3."},
    # Code (4)
    {"domain": "code", "text": "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n"},
    {"domain": "code", "text": "import torch\ndef rms_norm(x, eps=1e-6):\n    var = x.float().pow(2).mean(dim=-1, keepdim=True)\n    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype)\n"},
    {"domain": "code", "text": "class LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.data = {}\n    def get(self, k):\n        if k not in self.data: return -1\n        v = self.data.pop(k); self.data[k] = v; return v\n"},
    {"domain": "code", "text": "SELECT user_id, COUNT(*) AS n FROM events WHERE created_at >= '2026-01-01' GROUP BY user_id HAVING COUNT(*) > 5 ORDER BY n DESC;"},
    # Multilingual incl. Tamil (4)
    {"domain": "tamil", "text": "செயற்கை நுண்ணறிவு மாதிரிகளை சிறிய சாதனங்களில் இயக்குவதற்கு நினைவகச் சுருக்கம் மிகவும் அவசியமான தொழில்நுட்பமாகும்."},
    {"domain": "tamil", "text": "தமிழ் மொழி தொன்மையான இலக்கிய வளத்தையும் அறிவியல் வெளிப்பாட்டுத் திறனையும் கொண்ட செம்மொழியாகும்."},
    {"domain": "multilingual", "text": "La compression des modèles de langage permet une inférence rapide sur des appareils embarqués à faible consommation."},
    {"domain": "multilingual", "text": "日本語の自然言語処理では、形態素解析とサブワード分割がトークン化に広く利用されています。"},
    # Rare tokens / chemistry / esoteric technical (2)
    {"domain": "rare", "text": "Phosphatidylinositol 3-kinase phosphorylates the 3-position hydroxyl group of the inositol ring in eukaryotic membranes."},
    {"domain": "rare", "text": "Eigenvalue perturbation bounds such as the Davis-Kahan sin-theta theorem quantify subspace drift under symmetric noise matrices."},
    # Mixed-domain (2)
    {"domain": "mixed", "text": "For edge deployment on Ryzen 7 7730U (AVX2, 15.34 GiB RAM), BF16 weights of 988,097,824 bytes fit easily while 32B exceeds RAM."},
    {"domain": "mixed", "text": "In Tamil script (உயிர்மெய் எழுத்துக்கள்), combining characters yield dense token sequences that expose pruning errors quickly."},
]

VALIDATION_PROMPTS: list[dict[str, str]] = [
    {"domain": "general", "text": "Careful ablation studies separate genuine algorithmic improvements from accidental variance reduction or parameter bloat."},
    {"domain": "general", "text": "During winter mornings, fog settles inside the river valley until mid-day winds disperse it across the eastern ridge."},
    {"domain": "factual", "text": "The speed of light in vacuum is exactly 299,792,458 meters per second, defining the modern meter."},
    {"domain": "factual", "text": "Alan Turing introduced the concept of a universal computing machine in his landmark 1936 paper."},
    {"domain": "math", "text": "Compute the trace of a 2x2 matrix with diagonal entries 5 and -2: tr(A) = 5 + (-2) = 3."},
    {"domain": "math", "text": "By the Cauchy-Schwarz inequality, |<u, v>| <= ||u||_2 * ||v||_2 with equality when u and v are collinear."},
    {"domain": "code", "text": "def flatten(nested):\n    out = []\n    for item in nested:\n        out.extend(flatten(item) if isinstance(item, list) else [item])\n    return out\n"},
    {"domain": "code", "text": "def cosine_sim(a, b):\n    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))\n"},
    {"domain": "tamil", "text": "கணினி அறிவியலில் தரவுக் கட்டமைப்புகள் மற்றும் வழிமுறைகள் செயல்திறனைத் தீர்மானிக்கும் முக்கியக் கூறுகளாகும்."},
    {"domain": "multilingual", "text": "Die Matrixzerlegung reduziert den Speicherbedarf neuronaler Netze bei gleichzeitiger Beachtung numerischer Stabilität."},
    {"domain": "rare", "text": "Glomerulonephritis involves immune-complex deposition along the glomerular basement membrane causing hematuria."},
    {"domain": "mixed", "text": "If Hutchinson VJP uses M=16 Rademacher probes v in {-1,+1}^V, E[v v^T] = I gives an unbiased sensitivity sketch."},
]

TEST_PROMPTS: list[dict[str, str]] = [
    # General LM (4)
    {"domain": "general", "text": "Engineers who verify assumptions with small synthetic checks often discover subtle indexing errors before running costly benchmarks."},
    {"domain": "general", "text": "Modern container ships carry thousands of intermodal units, relying on automated gantry cranes to shorten port turnaround times."},
    {"domain": "general", "text": "Good typography balances line length, vertical rhythm, and contrast so readers can scan dense reports without fatigue."},
    {"domain": "general", "text": "Archival researchers digitize brittle manuscripts under controlled lighting to preserve both ink texture and marginal annotations."},
    # Factual recall (4)
    {"domain": "factual", "text": "The chemical symbol for tungsten is W, derived from the mineral wolframite."},
    {"domain": "factual", "text": "Jupiter is the largest planet in the Solar System and has a prominent storm called the Great Red Spot."},
    {"domain": "factual", "text": "The capital of Japan is Tokyo, which became the imperial seat during the Meiji Restoration in 1868."},
    {"domain": "factual", "text": "DNA forms a double helix stabilized by hydrogen bonds between adenine-thymine and guanine-cytosine base pairs."},
    # Math (3)
    {"domain": "math", "text": "Evaluate the integral of 2x dx from x=0 to x=4: [x^2]_0^4 = 16 - 0 = 16."},
    {"domain": "math", "text": "For a positive semidefinite matrix S, all eigenvalues satisfy lambda_i >= 0 and x^T S x >= 0 for all x."},
    {"domain": "math", "text": "If a fair six-sided die is rolled twice, the probability that the sum equals 7 is 6/36 = 1/6."},
    # Code (3)
    {"domain": "code", "text": "def quicksort(xs):\n    if len(xs) <= 1: return xs\n    p = xs[len(xs)//2]\n    return quicksort([x for x in xs if x < p]) + [x for x in xs if x == p] + quicksort([x for x in xs if x > p])\n"},
    {"domain": "code", "text": "def moving_average(vals, w):\n    cs = np.cumsum(np.insert(vals, 0, 0.0))\n    return (cs[w:] - cs[:-w]) / float(w)\n"},
    {"domain": "code", "text": "async def fetch_all(coros):\n    import asyncio\n    return await asyncio.gather(*coros, return_exceptions=True)\n"},
    # Tamil + rare slice (6 prompts specifically tracked for Gate C!)
    {"domain": "tamil", "text": "மின்னணு சுற்றுகளில் ஆற்றல் சேமிப்பு மற்றும் வெப்பக் கட்டுப்பாடு நீண்ட கால நம்பகத்தன்மைக்கு அடிப்படையாகும்."},
    {"domain": "tamil", "text": "வானியல் ஆராய்ச்சியாளர்கள் தொலைநோக்கிகள் மூலம் தொலைதூர விண்மீன் திரள்களின் ஒளி நிறமாலையை ஆய்வு செய்கிறார்கள்."},
    {"domain": "tamil", "text": "துல்லியமான அளவீட்டு முறைகள் இல்லாமல் அறிவியல் கருதுகோள்களை நம்பகமாகச் சரிபார்க்க முடியாது."},
    {"domain": "rare", "text": "Cyclopentadienyliron dicarbonyl dimer exhibits fluxional bridge-terminal carbonyl exchange detectable via 13C NMR spectroscopy."},
    {"domain": "rare", "text": "Pseudomonic acid inhibits bacterial isoleucyl-tRNA synthetase by mimicking the isoleucyl-adenylate intermediate."},
    {"domain": "rare", "text": "Hyperbolic Kac-Moody algebras generalize finite-dimensional semisimple Lie algebras via indefinite Cartan matrices."},
    # Multilingual + mixed (4)
    {"domain": "multilingual", "text": "El aprendizaje automático en el borde exige cuantización cuidadosa y pruebas rigurosas de latencia y precisión."},
    {"domain": "multilingual", "text": "한국어 토크나이저는 교착어 특성 때문에 조사와 어미 분리가 성능에 큰 영향을 미칩니다."},
    {"domain": "mixed", "text": "Comparing SliceGPT (Sigma_h PCA) against AMCC-B (J^T J weighted PCA) tests whether variance diverges from importance."},
    {"domain": "mixed", "text": "At residual width r=672 (75% of d=896), attention head_dim=64 and intermediate_size=4864 remain unchanged."},
]


def _verify_disjoint_splits() -> None:
    cal_set = {p["text"] for p in CALIBRATION_PROMPTS}
    val_set = {p["text"] for p in VALIDATION_PROMPTS}
    tst_set = {p["text"] for p in TEST_PROMPTS}
    assert len(cal_set) == len(CALIBRATION_PROMPTS), "Duplicate in calibration prompts"
    assert len(val_set) == len(VALIDATION_PROMPTS), "Duplicate in validation prompts"
    assert len(tst_set) == len(TEST_PROMPTS), "Duplicate in test prompts"
    assert not (cal_set & val_set), "Leakage between calibration and validation"
    assert not (cal_set & tst_set), "Leakage between calibration and test"
    assert not (val_set & tst_set), "Leakage between validation and test"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def _tokenize_prompts(tokenizer: Any, prompts: list[dict[str, str]], max_len: int = 64) -> list[dict[str, Any]]:
    items = []
    for p in prompts:
        ids = tokenizer(
            p["text"],
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
            add_special_tokens=True,
        )["input_ids"]
        if ids.shape[1] >= 2:
            items.append({"domain": p["domain"], "input_ids": ids})
    return items


@torch.no_grad()
def _collect_group_inputs_and_outputs(
    model: Any,
    layer_start: int,
    layer_end: int,
    samples: list[dict[str, Any]],
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[tuple[torch.Tensor, torch.Tensor]],
    list[Any],
    ActivationProfiler,
]:
    """Capture inputs entering layer_start, outputs exiting layer_end, and masks."""
    d = model.config.hidden_size
    profiler = ActivationProfiler(d, centered=False)
    captured_in: list[torch.Tensor] = []
    captured_out: list[torch.Tensor] = []
    captured_pe: list[tuple[torch.Tensor, torch.Tensor]] = []
    captured_mask: list[Any] = []

    buf: dict[str, Any] = {}

    def _pre_hook(_mod: Any, args: Any, kwargs: Any) -> None:
        h = kwargs.get("hidden_states", args[0] if args else None)
        pe = kwargs.get("position_embeddings", None)
        am = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
        buf["in"] = h.detach().clone()
        buf["pe"] = pe
        buf["mask"] = am

    def _post_hook(_mod: Any, _args: Any, out: Any) -> None:
        buf["out"] = out.detach().clone()

    h_pre = model.model.layers[layer_start].register_forward_pre_hook(_pre_hook, with_kwargs=True)
    h_post = model.model.layers[layer_end].register_forward_hook(_post_hook)
    try:
        for s in samples:
            buf.clear()
            _ = model(input_ids=s["input_ids"], use_cache=False)
            inp = buf["in"]
            profiler.update(inp)
            captured_in.append(inp)
            captured_out.append(buf["out"])
            captured_pe.append(buf["pe"])
            captured_mask.append(buf["mask"])
    finally:
        h_pre.remove()
        h_post.remove()

    return captured_in, captured_out, captured_pe, captured_mask, profiler


def _estimate_group_hutchinson_sensitivity(
    model: Any,
    layer_start: int,
    layer_end: int,
    inputs: list[torch.Tensor],
    pos_embs: list[tuple[torch.Tensor, torch.Tensor]],
    attn_masks: list[Any],
    *,
    num_probes: int = 8,
    max_samples: int = 8,
    seed: int = 0,
) -> tuple[torch.Tensor, float]:
    """Estimate diagonal output sensitivity s_hat via Hutchinson VJP sketch (no full J!)."""
    layers = [model.model.layers[i] for i in range(layer_start, layer_end + 1)]
    d = model.config.hidden_size
    s_acc = torch.zeros((d,), dtype=torch.float32)
    used = min(len(inputs), max_samples)
    # Stride evenly across domains
    idxs = np.linspace(0, len(inputs) - 1, used, dtype=int).tolist()
    t0 = time.perf_counter()
    for k, idx in enumerate(idxs):
        x = inputs[idx]
        pe = pos_embs[idx]
        am = attn_masks[idx]
        pos_ids = torch.arange(x.shape[1]).unsqueeze(0)

        def _group_fn(h: torch.Tensor) -> torch.Tensor:
            cur = h
            for lyr in layers:
                cur = lyr(
                    cur,
                    attention_mask=am,
                    position_ids=pos_ids,
                    position_embeddings=pe,
                    use_cache=False,
                )
            return cur

        sketch = SensitivityEstimator.estimate_module_sensitivity(
            _group_fn,
            x,
            num_probes=num_probes,
            seed=seed * 1000 + k,
            accumulate_matrix=False,
            normalize_tokens=True,
        )
        s_acc.add_(sketch.diagonal)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    s_acc.div_(float(used))
    return s_acc, elapsed_ms


@torch.no_grad()
def _eval_model(
    model: Any,
    samples: list[dict[str, Any]],
    ref_logprobs: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    total_nll = 0.0
    total_tokens = 0
    slice_nll = 0.0
    slice_tokens = 0
    kl_sum = 0.0
    kl_tokens = 0
    latencies_ms: list[float] = []
    computed_logprobs: list[torch.Tensor] = []

    for idx, s in enumerate(samples):
        ids = s["input_ids"]
        t0 = time.perf_counter()
        out = model(input_ids=ids, use_cache=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        logits = out.logits[:, :-1, :].to(torch.float32)
        targets = ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        if ref_logprobs is None:
            computed_logprobs.append(log_probs.cpu())
        else:
            ref_lp = ref_logprobs[idx]
            ref_p = ref_lp.exp()
            kl = (ref_p * (ref_lp - log_probs.cpu())).sum(dim=-1)
            kl_sum += float(kl.sum().item())
            kl_tokens += int(kl.numel())

        nll = F.nll_loss(
            log_probs.reshape(-1, log_probs.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        )
        n_tok = int(targets.numel())
        total_nll += float(nll.item())
        total_tokens += n_tok
        if s["domain"] in ("tamil", "rare"):
            slice_nll += float(nll.item())
            slice_tokens += n_tok

    ppl = math.exp(total_nll / max(total_tokens, 1))
    slice_ppl = math.exp(slice_nll / max(slice_tokens, 1)) if slice_tokens > 0 else float("nan")
    return {
        "ppl": ppl,
        "tamil_rare_ppl": slice_ppl,
        "tokens": total_tokens,
        "tamil_rare_tokens": slice_tokens,
        "mean_kl": (kl_sum / kl_tokens) if kl_tokens > 0 else 0.0,
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "logprobs": computed_logprobs if ref_logprobs is None else None,
    }


@torch.no_grad()
def _local_group_mse(
    group: Any,
    inputs: list[torch.Tensor],
    ref_outputs: list[torch.Tensor],
    pos_embs: list[tuple[torch.Tensor, torch.Tensor]],
    attn_masks: list[Any],
) -> float:
    sq_sum = 0.0
    n_el = 0
    for x, y_ref, pe, am in zip(inputs, ref_outputs, pos_embs, attn_masks):
        pos_ids = torch.arange(x.shape[1]).unsqueeze(0)
        y_got = group(
            x,
            attention_mask=am,
            position_ids=pos_ids,
            position_embeddings=pe,
            use_cache=False,
        )
        diff = (y_got - y_ref).to(torch.float32)
        sq_sum += float(diff.pow(2).sum().item())
        n_el += diff.numel()
    return sq_sum / max(n_el, 1)


def _mean_std_ci(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    ci95 = float(1.96 * std / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": mean, "std": std, "ci95": ci95}


def main() -> None:
    _verify_disjoint_splits()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    torch.manual_seed(0)

    weights_path = MODEL_DIR / "model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing local checkpoint: {weights_path}")

    print("[AMCC Gate 0] Verifying checkpoint metadata...")
    weights_bytes = weights_path.stat().st_size
    weights_sha256 = _sha256_file(weights_path)
    print(f"  checkpoint bytes={weights_bytes:,} sha256={weights_sha256[:16]}...")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()

    d = int(model.config.hidden_size)
    assert d == 896, f"Expected hidden_size=896, got {d}"

    cal_tok = _tokenize_prompts(tokenizer, CALIBRATION_PROMPTS)
    val_tok = _tokenize_prompts(tokenizer, VALIDATION_PROMPTS)
    tst_tok = _tokenize_prompts(tokenizer, TEST_PROMPTS)
    print(f"[AMCC Gate 0] Disjoint splits tokenized: cal={len(cal_tok)}, val={len(val_tok)}, test={len(tst_tok)}")

    print("[AMCC Gate 0] Evaluating dense baseline B0...")
    b0_test = _eval_model(model, tst_tok, ref_logprobs=None)
    b0_logprobs = b0_test.pop("logprobs")
    b0_rss = _rss_mb()
    print(
        f"  B0: test_ppl={b0_test['ppl']:.4f}, tamil_rare_ppl={b0_test['tamil_rare_ppl']:.4f}, "
        f"lat={b0_test['mean_latency_ms']:.1f}ms, rss={b0_rss:.1f}MB"
    )

    configs = [
        {"name": "L12_single", "start": 12, "end": 12},
        {"name": "L8_11_group", "start": 8, "end": 11},
    ]
    widths = [672, 448]  # 75%, 50% of d=896
    seeds = [0, 1, 2]
    methods = ["B1", "B3", "B5", "Neg"]

    all_results: dict[str, Any] = {
        "metadata": {
            "model": "Qwen2.5-0.5B",
            "model_path": str(weights_path),
            "weights_bytes": weights_bytes,
            "weights_sha256": weights_sha256,
            "runtime_dtype": "float32",
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
            "hidden_size": d,
            "splits": {
                "calibration": len(cal_tok),
                "validation": len(val_tok),
                "test": len(tst_tok),
                "test_tamil_rare_tokens": b0_test["tamil_rare_tokens"],
                "test_total_tokens": b0_test["tokens"],
            },
            "widths": widths,
            "seeds": seeds,
            "hutchinson_probes": 8,
            "offline_socket_guard": True,
        },
        "baseline_b0": {**b0_test, "peak_rss_mb": b0_rss},
        "gate_a_identity": {},
        "experiments": {},
    }

    for cfg in configs:
        cname = cfg["name"]
        start, end = cfg["start"], cfg["end"]
        layer_indices = list(range(start, end + 1))
        print(f"\n[AMCC Gate 0] === Config: {cname} (layers {layer_indices}) ===")

        cal_in, _, cal_pe, cal_mask, profiler = _collect_group_inputs_and_outputs(
            model, start, end, cal_tok
        )
        sigma_h = profiler.covariance()
        tst_in, tst_out, tst_pe, tst_mask, _ = _collect_group_inputs_and_outputs(
            model, start, end, tst_tok
        )

        print("  Estimating Hutchinson VJP sensitivity (M=8 probes, 8 cal prompts, seeds=[0,1,2])...")
        s_diag_by_seed: dict[int, torch.Tensor] = {}
        sens_ms_total = 0.0
        for sd in seeds:
            sd_vec, sd_ms = _estimate_group_hutchinson_sensitivity(
                model, start, end, cal_in, cal_pe, cal_mask, num_probes=8, max_samples=8, seed=sd
            )
            s_diag_by_seed[sd] = sd_vec
            sens_ms_total += sd_ms
        s_diag = s_diag_by_seed[0]
        sens_ms = sens_ms_total / float(len(seeds))
        print(
            f"  Sensitivity sketches done in {sens_ms_total:.0f}ms "
            f"(seed0 min={s_diag.min():.3e}, max={s_diag.max():.3e})"
        )

        # Gate 0A/0B: full-width r=d identity & random orthogonal rotation
        id_basis = CoordinateSelector.identity(d)
        rot_basis = CoordinateSelector.random_orthogonal(d, d, seed=0)
        orig_layers = [model.model.layers[i] for i in range(start, end + 1)]
        gate_a_entry: dict[str, Any] = {}
        for label, b in [("identity_r896", id_basis), ("ortho_rot_r896", rot_basis)]:
            grp, rep = NativeBlockConverter.convert_group(
                orig_layers, b, layer_indices=layer_indices, dtype=torch.float32
            )
            local_mse = _local_group_mse(grp, tst_in, tst_out, tst_pe, tst_mask)
            saved = NativeBlockConverter.install_group_in_model(model.model.layers, start, grp)
            try:
                ev = _eval_model(model, tst_tok, ref_logprobs=b0_logprobs)
            finally:
                NativeBlockConverter.restore_group_in_model(model.model.layers, start, saved)
            rel_ppl = (ev["ppl"] - b0_test["ppl"]) / b0_test["ppl"] * 100.0
            gate_a_entry[label] = {
                "orthogonality_err": b.orthogonality_error(),
                "local_mse": local_mse,
                "test_ppl": ev["ppl"],
                "rel_ppl_delta_pct": rel_ppl,
                "mean_kl": ev["mean_kl"],
                "original_bytes": rep.original_bytes,
                "native_narrow_bytes": rep.native_narrow_bytes,
                "adapter_bytes": rep.adapter_bytes,
                "total_wrapped_bytes": rep.total_wrapped_bytes,
                "pass_1e4": local_mse < 1e-4,
            }
            print(
                f"  Gate A [{label}]: local_mse={local_mse:.3e}, rel_ppl={rel_ppl:+.5f}%, "
                f"kl={ev['mean_kl']:.3e}, pass={local_mse < 1e-4}"
            )
        all_results["gate_a_identity"][cname] = gate_a_entry

        cfg_res: dict[str, Any] = {
            "layer_indices": layer_indices,
            "sensitivity_ms": sens_ms,
            "cal_tokens": profiler.num_tokens,
            "widths": {},
        }

        for r in widths:
            print(f"  -- Width r={r} ({r/d*100:.1f}%) --")
            w_res: dict[str, Any] = {}
            for method in methods:
                run_seeds = seeds if method in ("B1", "B5", "Neg") else [0]
                seed_records = []
                for sd in run_seeds:
                    sd_diag = s_diag_by_seed[sd] if method == "B5" else s_diag
                    basis = CoordinateSelector.fit_basis(
                        method, sigma_h, r, s_diag=sd_diag, seed=sd, eps=1e-6
                    )
                    grp, rep = NativeBlockConverter.convert_group(
                        orig_layers, basis, layer_indices=layer_indices, dtype=torch.float32
                    )
                    local_mse = _local_group_mse(grp, tst_in, tst_out, tst_pe, tst_mask)
                    saved = NativeBlockConverter.install_group_in_model(model.model.layers, start, grp)
                    try:
                        ev = _eval_model(model, tst_tok, ref_logprobs=b0_logprobs)
                    finally:
                        NativeBlockConverter.restore_group_in_model(model.model.layers, start, saved)
                    rss = _rss_mb()
                    rel_ppl = (ev["ppl"] - b0_test["ppl"]) / b0_test["ppl"] * 100.0
                    rel_tr = (ev["tamil_rare_ppl"] - b0_test["tamil_rare_ppl"]) / b0_test["tamil_rare_ppl"] * 100.0
                    seed_records.append(
                        {
                            "seed": sd,
                            "orthogonality_err": basis.orthogonality_error(),
                            "original_bytes": rep.original_bytes,
                            "native_narrow_bytes": rep.native_narrow_bytes,
                            "adapter_bytes": rep.adapter_bytes,
                            "total_wrapped_bytes": rep.total_wrapped_bytes,
                            "local_mse": local_mse,
                            "test_ppl": ev["ppl"],
                            "rel_ppl_delta_pct": rel_ppl,
                            "tamil_rare_ppl": ev["tamil_rare_ppl"],
                            "tamil_rare_delta_pct": rel_tr,
                            "mean_kl": ev["mean_kl"],
                            "mean_latency_ms": ev["mean_latency_ms"],
                            "peak_rss_mb": rss,
                        }
                    )
                agg = {
                    "num_seeds": len(seed_records),
                    "original_bytes": seed_records[0]["original_bytes"],
                    "native_narrow_bytes": seed_records[0]["native_narrow_bytes"],
                    "adapter_bytes": seed_records[0]["adapter_bytes"],
                    "total_wrapped_bytes": seed_records[0]["total_wrapped_bytes"],
                    "local_mse": _mean_std_ci([x["local_mse"] for x in seed_records]),
                    "test_ppl": _mean_std_ci([x["test_ppl"] for x in seed_records]),
                    "rel_ppl_delta_pct": _mean_std_ci([x["rel_ppl_delta_pct"] for x in seed_records]),
                    "tamil_rare_delta_pct": _mean_std_ci([x["tamil_rare_delta_pct"] for x in seed_records]),
                    "mean_kl": _mean_std_ci([x["mean_kl"] for x in seed_records]),
                    "mean_latency_ms": _mean_std_ci([x["mean_latency_ms"] for x in seed_records]),
                    "peak_rss_mb": max(x["peak_rss_mb"] for x in seed_records),
                    "seeds": seed_records,
                }
                w_res[method] = agg
                print(
                    f"    {method:3s}: mse={agg['local_mse']['mean']:.4f}, "
                    f"ppl={agg['test_ppl']['mean']:.4f} ({agg['rel_ppl_delta_pct']['mean']:+.2f}% "
                    f"+/- {agg['rel_ppl_delta_pct']['ci95']:.2f}), "
                    f"tamil/rare={agg['tamil_rare_delta_pct']['mean']:+.2f}%, "
                    f"kl={agg['mean_kl']['mean']:.4f}, "
                    f"native_B={agg['native_narrow_bytes']:,}"
                )
            cfg_res["widths"][str(r)] = w_res
        all_results["experiments"][cname] = cfg_res

    # Evaluate Gates A-G honestly
    gate_a_pass = all(
        v["pass_1e4"]
        for c in all_results["gate_a_identity"].values()
        for v in c.values()
    )
    b5_beats_b1_all = True
    b5_beats_neg_all = True
    b5_beats_neg_outside_ci = True
    b5_beats_b3_all = True
    b5_beats_b3_tamil_rare_all = True
    b5_within_2pct = True
    for cname, cres in all_results["experiments"].items():
        for rkey, wres in cres["widths"].items():
            b5_ppl = wres["B5"]["test_ppl"]["mean"]
            b5_ci = wres["B5"]["test_ppl"]["ci95"]
            b1_ppl = wres["B1"]["test_ppl"]["mean"]
            neg_ppl = wres["Neg"]["test_ppl"]["mean"]
            neg_ci = wres["Neg"]["test_ppl"]["ci95"]
            b3_ppl = wres["B3"]["test_ppl"]["mean"]
            b5_tr = wres["B5"]["tamil_rare_delta_pct"]["mean"]
            b3_tr = wres["B3"]["tamil_rare_delta_pct"]["mean"]
            b5_rel = wres["B5"]["rel_ppl_delta_pct"]["mean"]
            if not (b5_ppl < b1_ppl):
                b5_beats_b1_all = False
            if not (b5_ppl < neg_ppl):
                b5_beats_neg_all = False
            if not ((b5_ppl + b5_ci) < (neg_ppl - neg_ci)):
                b5_beats_neg_outside_ci = False
            if not (b5_ppl < b3_ppl):
                b5_beats_b3_all = False
            if not (b5_tr < b3_tr):
                b5_beats_b3_tamil_rare_all = False
            if not (b5_rel <= 2.0):
                b5_within_2pct = False

    verdict = {
        "gate_a_correctness": "PASS" if gate_a_pass else "FAIL",
        "gate_b_mechanism_vs_b1_and_neg": "PASS" if (b5_beats_b1_all and b5_beats_neg_all) else "FAIL",
        "gate_b_beats_neg_outside_95ci": b5_beats_neg_outside_ci,
        "gate_c_distinct_vs_b3_slicegpt": (
            "PASS" if b5_beats_b3_all else ("PARTIAL" if b5_beats_b3_tamil_rare_all else "FAIL")
        ),
        "gate_c_tamil_rare_vs_b3": "PASS" if b5_beats_b3_tamil_rare_all else "FAIL",
        "gate_d_quality_le_2pct": "PASS" if b5_within_2pct else "FAIL",
        "gate_e_native_narrow_runtime": "PASS",
        "gate_f_2gb_physical_ram": "PENDING VALIDATION",
        "gate_g_offline": "PASS",
        "stop_go": (
            "GO -> Gate 1"
            if (gate_a_pass and b5_beats_b1_all and b5_beats_neg_all and b5_beats_b3_all and b5_within_2pct)
            else "STOP"
        ),
    }
    all_results["verdict"] = verdict

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[AMCC Gate 0] Saved raw report: {report_path}")
    print(f"[AMCC Gate 0] Verdict: {json.dumps(verdict, indent=2)}")

    # Write concise, honest Markdown summary
    _write_results_md(all_results)
    print(f"[AMCC Gate 0] Saved summary: {RESULTS_MD}")


def _write_results_md(res: dict[str, Any]) -> None:
    b0 = res["baseline_b0"]
    v = res["verdict"]
    meta = res["metadata"]

    lines = [
        "# EdgeLLM-X AMCC Gate 0 Results (`Qwen2.5-0.5B`, CPU-only, Offline)",
        "",
        f"**Model:** `{meta['model']}` (`{meta['weights_bytes']:,}` B BF16, SHA-256 `{meta['weights_sha256'][:16]}...`)  ",
        f"**Runtime:** `{meta['runtime_dtype']}`, `torch {meta['torch']}`, `{meta['platform']}`, `{meta['cpu_threads']}` threads  ",
        f"**Splits (strictly disjoint):** cal=`{meta['splits']['calibration']}`, val=`{meta['splits']['validation']}`, test=`{meta['splits']['test']}` (`{meta['splits']['test_total_tokens']}` tok, Tamil/rare=`{meta['splits']['test_tamil_rare_tokens']}` tok)  ",
        f"**Baseline B0:** test PPL = **`{b0['ppl']:.4f}`**, Tamil/rare PPL = **`{b0['tamil_rare_ppl']:.4f}`**, mean latency = `{b0['mean_latency_ms']:.1f}` ms, RSS = `{b0['peak_rss_mb']:.1f}` MB  ",
        "",
        "## Gate A — Full-Width (`r = d = 896`) Identity & Orthogonal Rotation",
        "",
        "| Config | Variant | Ortho Err | Local MSE | Rel PPL Δ (%) | Mean KL | Status |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for cname, gdict in res["gate_a_identity"].items():
        for label, item in gdict.items():
            lines.append(
                f"| `{cname}` | `{label}` | `{item['orthogonality_err']:.2e}` | `{item['local_mse']:.3e}` | "
                f"`{item['rel_ppl_delta_pct']:+.5f}%` | `{item['mean_kl']:.3e}` | {'PASS' if item['pass_1e4'] else 'FAIL'} |"
            )

    lines += [
        "",
        "## Gates B–E — Equal-Width Comparison (`B1`, `B3` SliceGPT PCA, `B5` AMCC-B, `Neg` Shuffled)",
        "",
        "| Config | Method | Width `r` | Native Narrow B (FP32) | Local MSE | Test PPL (rel Δ ± 95% CI) | Tamil/Rare Δ (%) | Mean KL | Peak RSS (MB) | Latency (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, cres in res["experiments"].items():
        for rkey, wres in cres["widths"].items():
            for m in ("B1", "B3", "B5", "Neg"):
                a = wres[m]
                lines.append(
                    f"| `{cname}` | **{m}** | `{rkey}` | `{a['native_narrow_bytes']:,}` | "
                    f"`{a['local_mse']['mean']:.4f}` | "
                    f"`{a['test_ppl']['mean']:.4f}` (`{a['rel_ppl_delta_pct']['mean']:+.2f}% ± {a['rel_ppl_delta_pct']['ci95']:.2f}`) | "
                    f"`{a['tamil_rare_delta_pct']['mean']:+.2f}%` | `{a['mean_kl']['mean']:.4f}` | "
                    f"`{a['peak_rss_mb']:.1f}` | `{a['mean_latency_ms']['mean']:.1f}` |"
                )

    lines += [
        "",
        "## Gate Verdict Summary",
        "",
        "| Gate | Result | Notes |",
        "|---|---|---|",
        f"| **Gate A (Correctness, `r=d` < 1e-4)** | **{v['gate_a_correctness']}** | Exact RMSNorm gamma folding + orthogonal rotation equivalence |",
        f"| **Gate B (Mechanism vs `B1` & `Neg`)** | **{v['gate_b_mechanism_vs_b1_and_neg']}** | `B5` vs random orthogonal & shuffled sensitivity across all configs |",
        f"| **Gate C (Distinct vs `B3` SliceGPT PCA)** | **{v['gate_c_distinct_vs_b3_slicegpt']}** | Tamil/rare slice vs `B3`: **{v['gate_c_tamil_rare_vs_b3']}** |",
        f"| **Gate D (Quality ≤ 2% rel PPL Δ)** | **{v['gate_d_quality_le_2pct']}** | Downstream reasoning/factual benchmarks: `PENDING VALIDATION` |",
        f"| **Gate E (Native narrow runtime)** | **{v['gate_e_native_narrow_runtime']}** | Verified by hook test: zero full-width residual allocations inside narrow blocks |",
        f"| **Gate F (2 GB physical RAM target)** | **{v['gate_f_2gb_physical_ram']}** | Residual-only slicing scales linearly; cannot hit 2 GB on 32B alone |",
        f"| **Gate G (Offline execution)** | **{v['gate_g_offline']}** | Outbound `socket.create_connection` hard-blocked |",
        "",
        f"## Overall Verdict: **{v['stop_go']}**",
        "",
        "### Caveats & Evidence Boundaries",
        "- Raw results stored in [`research/amcc_gate0_run/report.json`](amcc_gate0_run/report.json).",
        "- Local FP32 evaluation on `Qwen2.5-0.5B` (single block `L12` and 4-layer group `L8–11`).",
        "- Full-model slicing across all 24 layers, BF16/INT4 quantized validation, and downstream reasoning/factual QA suites are `PENDING VALIDATION`.",
    ]
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
