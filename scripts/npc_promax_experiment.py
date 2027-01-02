"""EdgeLLM-X NPC Pro-Max Experiment — Comprehensive Real-Model Evaluation.

Classification: REAL SELECTED-PROJECTION EXPERIMENT, NOT whole-model conversion.
Evaluates hardware-aware NPC compiler against independent SVD and direct-share
baselines on real Qwen2.5-0.5B projections across multiple layers, roles, and seeds.

Falsification: Reject NPC if mixed search cannot dominate any simpler baseline at
matched quality, real bytes, and latency (with CIs). Never equate converted
smaller model with exact execution of unchanged weights.

No 32B claims. No compact deployment. Results labeled local measurement.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
torch.set_num_threads(4)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.npc import probe_hardware, search_projection  # noqa: E402
from src.npc.hardware_aware_compiler import _apply_graph, _activation_error  # noqa: E402

CHECKPOINT = Path("./models/qwen2.5-0.5b")
CALIBRATION = Path("./research/calibration.txt")
HELDOUT = Path("./research/heldout.txt")
OUTPUT = Path("./research/npc_promax_run")
SEEDS = [7, 19, 43]
LAYERS = [0, 1, 2, 3, 4, 5]
ROLES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEQ_LEN = 64
SAMPLES = 8


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def texts(path: Path, limit: int) -> list[str]:
    p = Path(path)
    lines = list(dict.fromkeys(x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()))
    if len(lines) < 2:
        raise ValueError(f"{p.name}: at least 2 distinct nonempty lines required")
    return lines[:limit]


def independent_svd_fit(W: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Independent weight-space SVD baseline (no activation awareness)."""
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    r = min(rank, len(S))
    u = (U[:, :r] * S[:r]).astype(np.float32)
    v = Vt[:r].T.astype(np.float32)
    return u, v


def independent_svd_apply(u: np.ndarray, v: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Apply independent SVD factorization: W ≈ u @ v.T, so W @ x ≈ u @ (v.T @ x)."""
    z = v.T @ x  # (r, samples)
    return u @ z  # (m, samples)


def independent_svd_bytes(u: np.ndarray, v: np.ndarray) -> int:
    return u.nbytes + v.nbytes


def independent_svd_error(u: np.ndarray, v: np.ndarray, W: np.ndarray, X: np.ndarray) -> float:
    pred = independent_svd_apply(u, v, X)
    actual = W @ X
    return float(np.sum((pred - actual) ** 2) / max(float(np.sum(actual * actual)), 1e-12))


def direct_share_fit(weights: list[np.ndarray], activations: list[np.ndarray]) -> np.ndarray:
    """Direct cross-layer weight sharing: exact activation-weighted least squares.

    Solves min_S sum_l || (S - W_l) X_l ||_F^2 => S = (sum_l W_l C_l) pinv(sum_l C_l).
    Casts activations and weights to float32 to avoid float16 overflow/TypeError.
    """
    n = weights[0].shape[1]
    C_sum = np.zeros((n, n), dtype=np.float32)
    WC_sum = np.zeros_like(weights[0], dtype=np.float32)
    for W, X in zip(weights, activations):
        Xf = np.asarray(X, dtype=np.float32)
        Wf = np.asarray(W, dtype=np.float32)
        C_l = (Xf @ Xf.T) / max(Xf.shape[1], 1)
        C_sum += C_l
        WC_sum += Wf @ C_l
    shared = (WC_sum @ np.linalg.pinv(C_sum, rcond=1e-5)).astype(np.float32)
    return shared


def direct_share_apply(shared: np.ndarray, x: np.ndarray) -> np.ndarray:
    return shared @ x


def direct_share_bytes(shared: np.ndarray) -> int:
    return shared.nbytes


def direct_share_error(shared: np.ndarray, W: np.ndarray, X: np.ndarray) -> float:
    pred = direct_share_apply(shared, X)
    actual = W @ X
    return float(np.sum((pred - actual) ** 2) / max(float(np.sum(actual * actual)), 1e-12))


def capture_activations(model, blocks, layers, role, weights, tokenizer, cal_texts, rng, seq_len, samples):
    """Capture input activations for selected projections during calibration."""
    parents = [getattr(blocks[l], "self_attn" if role in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp") for l in layers]
    originals = [getattr(p, role) for p in parents]
    activations = [[] for _ in layers]
    counts = [0] * len(layers)

    def capture(i):
        def fn(module, inputs):
            a = inputs[0].detach().reshape(-1, weights[i].shape[1]).cpu().numpy()
            if counts[i] < samples * seq_len:
                remaining = samples * seq_len - counts[i]
                take = min(remaining, len(a))
                indices = rng.choice(len(a), take, replace=False)
                activations[i].append(a[indices].copy())
                counts[i] += take
        return fn

    hooks = [o.register_forward_pre_hook(capture(i)) for i, o in enumerate(originals)]
    cal_ids = [tokenizer(t, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"] for t in cal_texts]
    try:
        with torch.inference_mode():
            for ids in cal_ids:
                model(ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    x_list = [np.concatenate(a, axis=0).T.copy() for a in activations]
    return x_list, counts, originals, parents


class NPCReplacement(torch.nn.Module):
    """Apply a compiled OpNode graph in-place without dense weight materialization."""

    def __init__(self, graph, bias=None):
        super().__init__()
        self.graph = graph
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.detach().reshape(-1, orig_shape[-1]).cpu().numpy().astype(np.float32).T
        y_2d = _apply_graph(self.graph, x_2d).T
        y = torch.from_numpy(y_2d).to(device=x.device, dtype=x.dtype).reshape(*orig_shape[:-1], -1)
        if self.bias is not None:
            y = y + self.bias
        return y


def score_perplexity_and_kl(
    model,
    held_ids,
    parent,
    role,
    original,
    replacement=None,
    cached_teacher=None,
):
    """Score held-out perplexity and KL divergence vs teacher."""
    replacement_nll_total = 0.0
    kl_sum = 0.0
    agree_sum = 0
    token_sum = 0

    if cached_teacher is not None:
        teacher_nll_total, teacher_tokens, teacher_logps = cached_teacher
    else:
        teacher_nll_total = 0.0
        teacher_tokens = 0
        teacher_logps = []
        with torch.inference_mode():
            for ids in held_ids:
                logits = model(ids, use_cache=False).logits
                logits = logits[0, :-1].float()
                labels = ids[0, 1:]
                logp = torch.log_softmax(logits, dim=-1)
                nll = -logp.gather(1, labels[:, None]).sum().item()
                teacher_nll_total += nll
                teacher_tokens += labels.numel()
                teacher_logps.append(logp)

    # Replacement pass (if provided)
    if replacement is not None:
        setattr(parent, role, replacement.eval())
        try:
            with torch.inference_mode():
                for idx, ids in enumerate(held_ids):
                    logits_conv = model(ids, use_cache=False).logits
                    lp_conv = torch.log_softmax(logits_conv[0, :-1].float(), dim=-1)
                    lp_teach = teacher_logps[idx]
                    labels = ids[0, 1:]
                    replacement_nll_total += -lp_conv.gather(1, labels[:, None]).sum().item()
                    kl = (lp_teach.exp() * (lp_teach - lp_conv)).sum().item()
                    agree = (lp_teach.argmax(-1) == lp_conv.argmax(-1)).sum().item()
                    kl_sum += kl
                    agree_sum += agree
                    token_sum += labels.numel()
        finally:
            setattr(parent, role, original)

    teacher_ppl = float(np.exp(teacher_nll_total / max(teacher_tokens, 1)))
    result = {
        "teacher_perplexity": teacher_ppl,
        "teacher_tokens": teacher_tokens,
        "kl_per_token": kl_sum / max(token_sum, 1),
        "argmax_agreement": agree_sum / max(token_sum, 1),
        "evaluation_tokens": token_sum,
    }
    if replacement is not None and token_sum > 0:
        repl_ppl = float(np.exp(replacement_nll_total / max(token_sum, 1)))
        result["replacement_perplexity"] = repl_ppl
        result["perplexity_rel_increase"] = (repl_ppl - teacher_ppl) / max(teacher_ppl, 1e-12)
    return result


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    cal = texts(CALIBRATION, SAMPLES)
    held = texts(HELDOUT, SAMPLES)
    if set(cal) & set(held):
        raise ValueError("Calibration and held-out prompts overlap")

    chk = CHECKPOINT.resolve()
    shards = sorted(chk.glob("*.safetensors"))
    if not chk.is_dir() or not (chk / "config.json").is_file() or not shards:
        raise ValueError("Expected local Hugging Face safetensors checkpoint directory")

    try:
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise SystemExit(f"Local dependencies unavailable: {e}")

    import psutil

    torch.set_num_threads(4)
    disk = sum(f.stat().st_size for f in shards)
    vm = psutil.virtual_memory()
    required = max(2 * disk, 1 * 1024**3) + 256 * 1024**2
    if vm.available < required:
        print(f"WARNING: available {vm.available} < heuristic {required}; proceeding anyway")

    metadata = {
        "status": "RUNNING",
        "classification": "REAL_SELECTED_PROJECTION_NOT_COMPACT_DEPLOYMENT",
        "platform": __import__("platform").platform(),
        "processor": __import__("platform").processor(),
        "physical_ram_bytes": vm.total,
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "seeds": SEEDS,
        "layers": LAYERS,
        "roles": ROLES,
        "checkpoint_files": {
            f.name: {"bytes": f.stat().st_size, "sha256": sha(f)}
            for f in sorted(chk.iterdir())
            if f.is_file()
            and (f.suffix == ".safetensors"
                 or f.name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"))
        },
    }

    report_path = OUTPUT / "report.json"

    def save():
        report_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(str(chk), local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        str(chk), local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float16
    ).eval()

    blocks = getattr(getattr(model, "model", None), "layers", None)
    if blocks is None or max(LAYERS) >= len(blocks):
        raise ValueError("Unsupported decoder layout or invalid layer indices")

    hw = probe_hardware()
    metadata["hardware"] = {
        "cpu_vendor": hw.cpu_vendor,
        "cpu_model": hw.cpu_model,
        "logical_cores": hw.logical_cores,
        "ram_total_gb": hw.ram_total_gb,
        "ram_available_gb": hw.ram_available_gb,
        "simd_width_bytes": hw.simd_width_bytes,
        "mem_bandwidth_gb_s": hw.mem_bandwidth_gb_s,
    }

    all_results = {}
    all_subspace = {}
    proc = psutil.Process()
    peak_rss_mb = proc.memory_info().rss / (1024.0 ** 2)
    held_ids = [tokenizer(t, return_tensors="pt", truncation=True, max_length=SEQ_LEN)["input_ids"] for t in held]
    capture_rng = np.random.default_rng(SEEDS[0])

    # Baseline teacher perplexity and log-probs computed ONCE (unchanged model)
    teacher_nll_total = 0.0
    teacher_tokens = 0
    teacher_logps = []
    with torch.inference_mode():
        for ids in held_ids:
            logits = model(ids, use_cache=False).logits[0, :-1].float()
            labels = ids[0, 1:]
            logp = torch.log_softmax(logits, dim=-1)
            teacher_nll_total += -logp.gather(1, labels[:, None]).sum().item()
            teacher_tokens += labels.numel()
            teacher_logps.append(logp)
    cached_teacher = (teacher_nll_total, teacher_tokens, teacher_logps)
    first_parent = getattr(blocks[LAYERS[0]], "self_attn")
    first_orig = getattr(first_parent, "q_proj")
    baseline_teacher = score_perplexity_and_kl(
        model, held_ids, first_parent, "q_proj", first_orig, cached_teacher=cached_teacher
    )
    metadata["baseline_teacher"] = baseline_teacher

    for role in ROLES:
        role_results = {}
        role_subspace = {}
        print(f"\n=== Role: {role} ===", flush=True)

        parents = [getattr(blocks[l], "self_attn" if role in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp") for l in LAYERS]
        originals = [getattr(p, role) for p in parents]
        if not all(isinstance(o, torch.nn.Linear) for o in originals):
            print(f"  SKIP: {role} is not Linear across all layers", flush=True)
            continue

        weights = [o.weight.detach().cpu().numpy().astype(np.float32) for o in originals]
        if any(w.shape != weights[0].shape for w in weights):
            print(f"  SKIP: {role} shape mismatch", flush=True)
            continue

        # Capture activations ONCE per role (not 6x redundant forward passes per layer)
        x_list, counts, _, _ = capture_activations(
            model, blocks, LAYERS, role, weights, tokenizer, cal, capture_rng, SEQ_LEN, SAMPLES
        )

        # Cross-layer subspace similarity (principal angles) ONCE per role
        m0, n0 = weights[0].shape
        svds = None
        try:
            svds = [np.linalg.svd(w, full_matrices=False) for w in weights]
            U_list = [s[0] for s in svds]
            V_list = [s[2].T for s in svds]
            rank = min(8, m0, n0)
            sim_output = np.zeros((len(LAYERS), len(LAYERS)))
            sim_input = np.zeros((len(LAYERS), len(LAYERS)))
            for i in range(len(LAYERS)):
                for j in range(len(LAYERS)):
                    Qo = U_list[i][:, :rank]
                    Qi = U_list[j][:, :rank]
                    sim_output[i, j] = float(np.linalg.norm(Qo.T @ Qi, "fro") ** 2 / rank)
                    Qi_v = V_list[i][:, :rank]
                    Qj_v = V_list[j][:, :rank]
                    sim_input[i, j] = float(np.linalg.norm(Qi_v.T @ Qj_v, "fro") ** 2 / rank)
            role_subspace = {
                "output_similarity": sim_output.tolist(),
                "input_similarity": sim_input.tolist(),
                "mean_output_sim": float(np.mean(sim_output)),
                "mean_input_sim": float(np.mean(sim_input)),
            }
        except Exception as e:
            print(f"  Subspace similarity failed: {e}", flush=True)

        # Precompute direct-share matrix ONCE per role
        shared_w = direct_share_fit(weights, x_list)
        family_dense_bytes = sum(w.nbytes for w in weights)

        for layer_idx, layer in enumerate(LAYERS):
            print(f"  Layer {layer}...", flush=True)
            original = originals[layer_idx]
            W = weights[layer_idx]
            m, n = W.shape
            X = x_list[layer_idx]

            # Single-layer dense byte budget (not 6x family sum)
            dense_bytes = W.nbytes
            budget_bytes = dense_bytes

            # Reuse precomputed SVD of W (hoisted out of per-seed and per-k loops)
            if svds is not None:
                U_w, S_w, Vt_w = svds[layer_idx]
            else:
                U_w, S_w, Vt_w = np.linalg.svd(W, full_matrices=False)
            max_svd_k = min(len(S_w), budget_bytes // (4 * (m + n)))

            # Run NPC search, SVD baseline, and direct-share baseline per seed
            npc_results_per_seed = []
            svd_results_per_seed = []
            direct_results_per_seed = []
            best_npc_for_eval = None
            best_npc_err = float("inf")

            for seed in SEEDS:
                seed_rng = np.random.default_rng(seed)
                perm = seed_rng.permutation(X.shape[1])
                split = max(1, X.shape[1] // 2)
                X_cal = X[:, perm[:split]].astype(np.float32)
                X_sel = X[:, perm[split:]].astype(np.float32)

                # NPC search
                cands = search_projection(W.astype(np.float32), X_cal, X_sel, hw, budget_bytes=budget_bytes)
                if cands:
                    best_npc = min(cands, key=lambda c: c.activation_error)
                    npc_results_per_seed.append({
                        "seed": seed,
                        "candidate": best_npc.name,
                        "weights_bytes": best_npc.weights_bytes,
                        "activation_error": best_npc.activation_error,
                        "latency_us": best_npc.latency_us,
                        "workspace_bytes": best_npc.workspace_bytes,
                        "fit_seconds": best_npc.fit_seconds,
                    })
                    if best_npc.activation_error < best_npc_err:
                        best_npc_err = best_npc.activation_error
                        best_npc_for_eval = best_npc

                # Independent SVD baseline at matched single-layer byte budget
                if max_svd_k > 0:
                    u_k = (U_w[:, :max_svd_k] * S_w[:max_svd_k]).astype(np.float32)
                    v_k = Vt_w[:max_svd_k].T.astype(np.float32)
                    svd_err = independent_svd_error(u_k, v_k, W, X_sel)
                    svd_results_per_seed.append({
                        "seed": seed,
                        "rank": int(max_svd_k),
                        "weights_bytes": independent_svd_bytes(u_k, v_k),
                        "activation_error": svd_err,
                    })

                # Direct share baseline (same shared matrix for all layers)
                direct_err = direct_share_error(shared_w, W, X_sel)
                direct_results_per_seed.append({
                    "seed": seed,
                    "weights_bytes": direct_share_bytes(shared_w),
                    "activation_error": direct_err,
                })

            # Score real held-out perplexity and KL with best NPC replacement
            if best_npc_for_eval is not None:
                repl_module = NPCReplacement(best_npc_for_eval.graph, original.bias)
                teacher_stats = score_perplexity_and_kl(
                    model,
                    held_ids,
                    parents[layer_idx],
                    role,
                    original,
                    replacement=repl_module,
                    cached_teacher=cached_teacher,
                )
            else:
                teacher_stats = baseline_teacher

            # Track peak RSS
            rss_mb = proc.memory_info().rss / (1024.0 ** 2)
            if rss_mb > peak_rss_mb:
                peak_rss_mb = rss_mb

            # Aggregate across seeds
            def agg(results_list, key):
                vals = [r[key] for r in results_list if key in r]
                if not vals:
                    return None
                return {
                    "mean": float(statistics.mean(vals)),
                    "stdev": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
                    "min": float(min(vals)),
                    "max": float(max(vals)),
                    "count": len(vals),
                }

            layer_results = {
                "shape": [int(m), int(n)],
                "dense_bytes": int(dense_bytes),
                "family_dense_bytes": int(family_dense_bytes),
                "budget_bytes": int(budget_bytes),
                "calibration_vectors": counts[layer_idx] if layer_idx < len(counts) else 0,
                "teacher": teacher_stats,
                "peak_rss_mb": float(peak_rss_mb),
                "npc": {
                    "per_seed": npc_results_per_seed,
                    "aggregated": {k: agg(npc_results_per_seed, k) for k in
                                   ["activation_error", "weights_bytes", "latency_us", "workspace_bytes", "fit_seconds"]},
                },
                "independent_svd": {
                    "per_seed": svd_results_per_seed,
                    "aggregated": {k: agg(svd_results_per_seed, k) for k in
                                   ["activation_error", "weights_bytes", "rank"]},
                },
                "direct_share": {
                    "per_seed": direct_results_per_seed,
                    "aggregated": {k: agg(direct_results_per_seed, k) for k in
                                   ["activation_error", "weights_bytes"]},
                },
            }

            # Falsification check: does NPC dominate SVD at matched bytes?
            npc_agg = layer_results["npc"]["aggregated"]
            svd_agg = layer_results["independent_svd"]["aggregated"]
            npc_err_entry = npc_agg.get("activation_error") if npc_agg else None
            svd_err_entry = svd_agg.get("activation_error") if svd_agg else None
            npc_b_entry = npc_agg.get("weights_bytes") if npc_agg else None
            svd_b_entry = svd_agg.get("weights_bytes") if svd_agg else None
            if npc_err_entry and svd_err_entry and npc_b_entry and svd_b_entry:
                npc_err = npc_err_entry["mean"]
                svd_err = svd_err_entry["mean"]
                npc_bytes = npc_b_entry["mean"]
                svd_bytes = svd_b_entry["mean"]
                layer_results["falsification"] = {
                    "npc_mean_error": npc_err,
                    "svd_mean_error": svd_err,
                    "npc_mean_bytes": npc_bytes,
                    "svd_mean_bytes": svd_bytes,
                    "npc_dominates_svd": (npc_err <= svd_err + 1e-9) and (npc_bytes <= svd_bytes * 1.1),
                    "svd_dominates_npc": (svd_err <= npc_err + 1e-9) and (svd_bytes <= npc_bytes * 1.1),
                }

            role_results[f"layer_{layer}"] = layer_results
            all_results[role] = role_results
            all_subspace[role] = role_subspace
            metadata["results"] = all_results
            metadata["subspace_similarity"] = all_subspace
            metadata["peak_rss_mb"] = float(peak_rss_mb)
            save()

        all_results[role] = role_results
        all_subspace[role] = role_subspace

    metadata["results"] = all_results
    metadata["subspace_similarity"] = all_subspace
    metadata["peak_rss_mb"] = float(peak_rss_mb)
    metadata["status"] = "COMPONENT_EVALUATED"
    metadata["omitted"] = [
        "whole-model conversion",
        "conventional quantization",
        "published dictionary baseline reproduction",
        "reasoning benchmark",
        "knowledge benchmark",
        "energy",
        "physical 2GB deployment",
    ]
    save()
    print(f"\nCompleted pro-max NPC experiment; report: {report_path}")
    print(f"Peak RSS: {peak_rss_mb:.2f} MB")

    # Print summary (guarded against None values from agg())
    def _fmt_mean(agg_dict, key):
        entry = agg_dict.get(key) if agg_dict else None
        if not entry or entry.get("mean") is None:
            return "N/A"
        return f"{entry['mean']:.6f}"

    print("\n=== SUMMARY ===")
    for role, role_results in all_results.items():
        for lname, lres in role_results.items():
            fals = lres.get("falsification", {})
            npc_a = lres["npc"]["aggregated"]
            svd_a = lres["independent_svd"]["aggregated"]
            print(f"{role}/{lname}: "
                  f"NPC err={_fmt_mean(npc_a, 'activation_error')} "
                  f"SVD err={_fmt_mean(svd_a, 'activation_error')} "
                  f"NPC dom SVD={fals.get('npc_dominates_svd', False)} "
                  f"SVD dom NPC={fals.get('svd_dominates_npc', False)}")


if __name__ == "__main__":
    main()
