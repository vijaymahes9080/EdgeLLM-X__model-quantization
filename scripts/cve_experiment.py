"""Phase 0 CVE/DVC real-model experiment on local Qwen2.5-0.5B.

Runs completely offline using models/qwen2.5-0.5b/model.safetensors
(model.embed_tokens.weight, tied lm_head, 151936 x 896, BF16).

Compares:
  - A. Exhaustive Ref (in-memory float32 CPU)
  - B. Blockwise SSD (sequential buffered read of raw BF16 matrix from disk)
  - Random-Cluster (negative control, SPH K=1024)
  - E. DVC-Sph (K=1024)
  - F. DVC-Grp (K=1024, G in {4, 8, 16, 32})
  - G. DVC-Int (K=512, matched metadata byte budget)
  - H. DVC-Hyb (K=340, G=16, matched metadata byte budget)
  - Offline Oracle (diagnostic upper bound on pruning for K=1024 partition)

Outputs:
  - research/cve_run/report.json
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cve import (
    CVDXIndex,
    bf16_uint16_to_float32,
    build_cvdx_index,
    cve_greedy_step,
    reference_argmax_exhaustive,
    reference_dot_exact,
)
from src.cve.index import _assign_clusters

MODEL_DIR = REPO_ROOT / "models" / "qwen2.5-0.5b"
SAFETENSORS_PATH = MODEL_DIR / "model.safetensors"
REPORT_PATH = REPO_ROOT / "research" / "cve_run" / "report.json"

PROMPTS: dict[str, list[str]] = {
    "multilingual": [
        "வணக்கம்! செயற்கை நுண்ணறிவு எவ்வாறு வேலை செய்கிறது? சுருக்கமாக விளக்குங்கள்:",
        "Translate to Tamil and Japanese: 'Small devices can run efficient models.'",
    ],
    "rare_token": [
        "Define the terms: sesquipedalian, floccinaucinihilipilification, and antidisestablishmentarianism.",
        "List rare chemical isotopes such as Technetium-99m, Protactinium-231, and Lawrencium-266:",
    ],
    "coding": [
        "def binary_search_left(arr: list[int], target: int) -> int:\n    ",
        "Write a Rust function that computes CRC32 using polynomial 0xEDB88320:\nfn crc32(",
    ],
    "reasoning": [
        "If 3 machines take 3 minutes to make 3 widgets, how long do 100 machines take to make 100 widgets? Step by step:",
        "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. Explain carefully:",
    ],
    "near_tie": [
        "Choose strictly one digit between 0 and 9 at random:",
        "Pick the next letter in this list: A, B, C, D, E, F, G,",
    ],
}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def git_commit_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True)
            .strip()
        )
    except Exception:
        return "unknown"


def get_rss_mb(proc: psutil.Process) -> float:
    return float(proc.memory_info().rss) / (1024.0 * 1024.0)


def collect_hidden_states(
    max_new_tokens: int = 6,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Run real autoregressive greedy inference on local Qwen2.5-0.5B to collect final hidden states."""
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        dtype=torch.float32,
    )
    model.eval()

    hidden_states: list[np.ndarray] = []
    categories: list[str] = []
    ttft_ms_list: list[float] = []
    decode_tokens_total = 0
    decode_time_s_total = 0.0

    with torch.no_grad():
        for category, prompt_list in PROMPTS.items():
            for prompt in prompt_list:
                inputs = tokenizer(prompt, return_tensors="pt")
                input_ids = inputs["input_ids"]

                t0 = time.perf_counter()
                out = model.model(input_ids=input_ids, use_cache=True)
                last_h = out.last_hidden_state[:, -1, :]  # (1, d)
                past_kv = out.past_key_values
                next_logits = model.lm_head(last_h)
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
                t1 = time.perf_counter()
                ttft_ms_list.append((t1 - t0) * 1000.0)

                hidden_states.append(last_h[0].to(torch.float32).cpu().numpy())
                categories.append(category)

                t_dec_start = time.perf_counter()
                cur_tok = next_tok
                for _ in range(max_new_tokens - 1):
                    out = model.model(
                        input_ids=cur_tok,
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    last_h = out.last_hidden_state[:, -1, :]
                    past_kv = out.past_key_values
                    next_logits = model.lm_head(last_h)
                    cur_tok = torch.argmax(next_logits, dim=-1, keepdim=True)

                    hidden_states.append(last_h[0].to(torch.float32).cpu().numpy())
                    categories.append(category)
                    decode_tokens_total += 1
                decode_time_s_total += time.perf_counter() - t_dec_start

    gen_stats = {
        "num_prompts": sum(len(v) for v in PROMPTS.values()),
        "max_new_tokens_per_prompt": max_new_tokens,
        "num_hidden_states": len(hidden_states),
        "ttft_ms_mean": float(np.mean(ttft_ms_list)),
        "ttft_ms_p95": float(np.percentile(ttft_ms_list, 95)),
        "decode_tok_s_e2e_fp32": float(decode_tokens_total / max(decode_time_s_total, 1e-9)),
    }

    del model, tokenizer
    gc.collect()
    return np.stack(hidden_states, axis=0).astype(np.float32), categories, gen_stats


def load_raw_embed_bf16() -> np.ndarray:
    """Load exact unchanged BF16 model.embed_tokens.weight as uint16 [V, d]."""
    with safe_open(str(SAFETENSORS_PATH), framework="pt", device="cpu") as f:
        t = f.get_tensor("model.embed_tokens.weight")
    assert t.dtype == torch.bfloat16, f"Expected bfloat16, got {t.dtype}"
    # Reinterpret raw BF16 bits as uint16 without precision loss
    return t.view(torch.uint16).cpu().numpy().copy()


def benchmark_exhaustive_in_memory(
    weights_f32: np.ndarray,
    hidden_states: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    ref_tokens = np.empty(hidden_states.shape[0], dtype=np.int64)
    latencies_ms: list[float] = []
    for i, h in enumerate(hidden_states):
        t0 = time.perf_counter()
        ref_tokens[i] = reference_argmax_exhaustive(weights_f32, h, ref_dtype="float32")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    raw_bf16_bytes = int(weights_f32.shape[0] * weights_f32.shape[1] * 2)
    return ref_tokens, {
        "method": "A_exhaustive_ref_fp32",
        "index_metadata_bytes": 0,
        "total_cvdx_file_bytes": 0,
        "candidate_fraction_mean": 1.0,
        "candidate_fraction_p95": 1.0,
        "bound_slack_mean": 0.0,
        "logical_read_mb_per_tok": raw_bf16_bytes / (1024.0 * 1024.0),
        "aligned_4k_read_mb_per_tok": raw_bf16_bytes / (1024.0 * 1024.0),
        "head_latency_ms_mean": float(np.mean(latencies_ms)),
        "head_latency_ms_p95": float(np.percentile(latencies_ms, 95)),
        "greedy_match_pct": 100.0,
        "cert_violations": 0,
        "cache_state": "in_memory_ram",
    }


def benchmark_blockwise_ssd(
    raw_bf16_path: Path,
    vocab_size: int,
    hidden_dim: int,
    hidden_states: np.ndarray,
    ref_tokens: np.ndarray,
    chunk_rows: int = 8192,
) -> dict[str, Any]:
    """Method B: sequential buffered chunked read of the raw BF16 matrix from disk."""
    matches = 0
    latencies_ms: list[float] = []
    total_file_bytes = raw_bf16_path.stat().st_size
    row_bytes = hidden_dim * 2
    # Cap trials at first 10 hidden states if very slow? Actually reading 260 MB buffered takes ~0.1-0.3s each
    sample_n = min(len(hidden_states), 20)
    for i in range(sample_n):
        h = hidden_states[i]
        t0 = time.perf_counter()
        best_val = -np.inf
        best_idx = vocab_size
        with open(raw_bf16_path, "rb") as f:
            row_start = 0
            while row_start < vocab_size:
                n_rows = min(chunk_rows, vocab_size - row_start)
                buf = f.read(n_rows * row_bytes)
                raw_u16 = np.frombuffer(buf, dtype="<u2").reshape(n_rows, hidden_dim)
                rows_f32 = bf16_uint16_to_float32(raw_u16)
                logits = rows_f32 @ h
                c_val = float(np.max(logits))
                if c_val > best_val:
                    best_val = c_val
                    ties = np.flatnonzero(logits == c_val)
                    best_idx = row_start + int(ties[0])
                elif c_val == best_val:
                    ties = np.flatnonzero(logits == c_val)
                    cand_idx = row_start + int(ties[0])
                    if cand_idx < best_idx:
                        best_idx = cand_idx
                row_start += n_rows
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if best_idx == int(ref_tokens[i]):
            matches += 1

    return {
        "method": "B_blockwise_ssd_buffered",
        "index_metadata_bytes": 0,
        "total_cvdx_file_bytes": total_file_bytes,
        "num_eval_probes": sample_n,
        "candidate_fraction_mean": 1.0,
        "candidate_fraction_p95": 1.0,
        "bound_slack_mean": 0.0,
        "logical_read_mb_per_tok": total_file_bytes / (1024.0 * 1024.0),
        "aligned_4k_read_mb_per_tok": total_file_bytes / (1024.0 * 1024.0),
        "head_latency_ms_mean": float(np.mean(latencies_ms)),
        "head_latency_ms_p95": float(np.percentile(latencies_ms, 95)),
        "greedy_match_pct": 100.0 * matches / sample_n,
        "cert_violations": 0,
        "cache_state": "warm_os_page_cache_buffered",
    }


def evaluate_cvdx_method(
    label: str,
    idx_path: Path,
    build_stats: dict[str, Any],
    weights_f32: np.ndarray,
    hidden_states: np.ndarray,
    categories: list[str],
    ref_tokens: np.ndarray,
    proc: psutil.Process,
) -> dict[str, Any]:
    vocab_size = weights_f32.shape[0]
    with CVDXIndex(idx_path, verify_on_open=True) as idx:
        assert idx.is_healthy(), f"{label} failed integrity: {idx.integrity_error}"
        resident_mb = get_rss_mb(proc)

        # Read cluster membership once for strict soundness verification
        clusters: list[np.ndarray] = []
        for c_id in range(idx.header.num_clusters):
            _, tids, _, _ = idx.read_cluster_block(c_id, as_float32=False)
            clusters.append(tids)

        matches = 0
        fallbacks = 0
        cert_violations = 0
        cand_fracs: list[float] = []
        logical_reads_mb: list[float] = []
        aligned_reads_mb: list[float] = []
        latencies_ms: list[float] = []
        bound_slacks: list[float] = []
        per_cat_fracs: dict[str, list[float]] = {}

        for i, h in enumerate(hidden_states):
            # 1. Soundness check across ALL clusters
            bounds = idx.compute_safe_upper_bounds(h, ref_dtype="float32")
            logits = reference_dot_exact(weights_f32, h, ref_dtype="float32")
            max_slack_sum = 0.0
            for c_id, tids in enumerate(clusters):
                max_c = float(np.max(logits[tids]))
                if bounds[c_id] < max_c:
                    cert_violations += 1
                max_slack_sum += float(bounds[c_id] - max_c)
            bound_slacks.append(max_slack_sum / len(clusters))

            # 2. Timed greedy step
            t0 = time.perf_counter()
            tok, info = cve_greedy_step(h, idx, weights_f32, ref_dtype="float32")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            if info["fallback"]:
                fallbacks += 1
            if tok == int(ref_tokens[i]):
                matches += 1
            cf = float(info["candidate_fraction"])
            cand_fracs.append(cf)
            logical_reads_mb.append(float(info["logical_bytes_read"]) / (1024.0 * 1024.0))
            aligned_reads_mb.append(float(info["aligned_4k_bytes_read"]) / (1024.0 * 1024.0))
            per_cat_fracs.setdefault(categories[i], []).append(cf)

        peak_rss_mb = get_rss_mb(proc)

    return {
        "method": label,
        "bound_type": build_stats["bound_type"],
        "num_clusters": build_stats["num_clusters"],
        "num_groups": build_stats["num_groups"],
        "index_metadata_bytes": build_stats["index_metadata_bytes"],
        "total_cvdx_file_bytes": build_stats["total_file_bytes"],
        "resident_ram_mb": resident_mb,
        "peak_rss_mb_after": peak_rss_mb,
        "num_eval_probes": len(hidden_states),
        "candidate_fraction_mean": float(np.mean(cand_fracs)),
        "candidate_fraction_p95": float(np.percentile(cand_fracs, 95)),
        "bound_slack_mean": float(np.mean(bound_slacks)),
        "logical_read_mb_per_tok": float(np.mean(logical_reads_mb)),
        "aligned_4k_read_mb_per_tok": float(np.mean(aligned_reads_mb)),
        "head_latency_ms_mean": float(np.mean(latencies_ms)),
        "head_latency_ms_p95": float(np.percentile(latencies_ms, 95)),
        "greedy_match_pct": 100.0 * matches / len(hidden_states),
        "fallbacks": fallbacks,
        "cert_violations": cert_violations,
        "per_category_candidate_frac_mean": {
            cat: float(np.mean(vals)) for cat, vals in sorted(per_cat_fracs.items())
        },
        "cache_state": "warm_os_page_cache_buffered",
    }


def compute_offline_oracle(
    clusters: list[np.ndarray],
    weights_f32: np.ndarray,
    hidden_states: np.ndarray,
    ref_tokens: np.ndarray,
) -> dict[str, Any]:
    """Diagnostic: for the K=1024 partition, fraction of vocab in the single winning cluster."""
    vocab_size = weights_f32.shape[0]
    tok_to_cluster = np.empty(vocab_size, dtype=np.int32)
    cluster_sizes = np.array([len(c) for c in clusters], dtype=np.int32)
    for c_id, tids in enumerate(clusters):
        tok_to_cluster[tids] = c_id
    fracs = [float(cluster_sizes[tok_to_cluster[int(t)]]) / float(vocab_size) for t in ref_tokens]
    return {
        "method": "Oracle_winning_cluster_diag",
        "num_clusters": len(clusters),
        "index_metadata_bytes": 0,
        "candidate_fraction_mean": float(np.mean(fracs)),
        "candidate_fraction_p95": float(np.percentile(fracs, 95)),
        "bound_slack_mean": 0.0,
        "greedy_match_pct": 100.0,
        "cert_violations": 0,
    }


def main() -> None:
    proc = psutil.Process(os.getpid())
    t_start = time.perf_counter()

    print(f"[CVE] Computing SHA-256 of {SAFETENSORS_PATH} ...")
    weights_sha256 = sha256_file(SAFETENSORS_PATH)
    print(f"[CVE] SHA-256: {weights_sha256}")

    print("[CVE] Collecting real held-out hidden states from Qwen2.5-0.5B ...")
    hidden_states, categories, gen_stats = collect_hidden_states(max_new_tokens=6)
    print(
        f"[CVE] Collected {gen_stats['num_hidden_states']} hidden states "
        f"(TTFT={gen_stats['ttft_ms_mean']:.1f} ms, decode={gen_stats['decode_tok_s_e2e_fp32']:.2f} tok/s)",
        flush=True,
    )

    print("[CVE] Loading unchanged BF16 model.embed_tokens.weight ...")
    raw_bf16 = load_raw_embed_bf16()
    vocab_size, hidden_dim = raw_bf16.shape
    weights_f32 = bf16_uint16_to_float32(raw_bf16)
    print(f"[CVE] Loaded {vocab_size} x {hidden_dim} BF16 ({raw_bf16.nbytes:,} B)")

    print("[CVE] Running A. Exhaustive FP32 CPU reference ...")
    ref_tokens, res_a = benchmark_exhaustive_in_memory(weights_f32, hidden_states)
    print(f"[CVE] A: {res_a['head_latency_ms_mean']:.2f} ms mean")

    results: list[dict[str, Any]] = [res_a]

    with tempfile.TemporaryDirectory(prefix="cve_dvc_") as tmpdir:
        tmp = Path(tmpdir)

        # Save raw BF16 matrix for Method B (blockwise sequential SSD read)
        raw_path = tmp / "embed_bf16.raw"
        raw_bf16.tofile(raw_path)
        print("[CVE] Running B. Blockwise sequential SSD read (buffered) ...")
        res_b = benchmark_blockwise_ssd(raw_path, vocab_size, hidden_dim, hidden_states, ref_tokens)
        print(f"[CVE] B: {res_b['head_latency_ms_mean']:.2f} ms mean ({res_b['num_eval_probes']} probes)")
        results.append(res_b)

        # Precompute clusterings once so E, F share exact K=1024 partition and budgets match ~3.7 MB
        print("[CVE] Building K=1024 MiniBatchKMeans clustering ...")
        c1024, cent1024 = _assign_clusters(weights_f32, 1024, "kmeans", seed=42, kmeans_iters=10)
        print("[CVE] Building K=1024 random-cluster negative control ...")
        crand, centrand = _assign_clusters(weights_f32, 1024, "random", seed=42)
        print("[CVE] Building K=512 MiniBatchKMeans clustering (for INT matched byte budget) ...")
        c512, cent512 = _assign_clusters(weights_f32, 512, "kmeans", seed=42, kmeans_iters=10)
        print("[CVE] Building K=340 MiniBatchKMeans clustering (for HYB matched byte budget) ...")
        c340, cent340 = _assign_clusters(weights_f32, 340, "kmeans", seed=42, kmeans_iters=10)

        specs = [
            ("Random_SPH_K1024", "SPH", 0, c1024 if False else crand, centrand),
            ("E_DVC_Sph_K1024", "SPH", 0, c1024, cent1024),
            ("F_DVC_Grp_K1024_G4", "GRP", 4, c1024, cent1024),
            ("F_DVC_Grp_K1024_G8", "GRP", 8, c1024, cent1024),
            ("F_DVC_Grp_K1024_G16", "GRP", 16, c1024, cent1024),
            ("F_DVC_Grp_K1024_G32", "GRP", 32, c1024, cent1024),
            ("G_DVC_Int_K512", "INT", 0, c512, cent512),
            ("H_DVC_Hyb_K340_G16", "HYB", 16, c340, cent340),
        ]

        for label, bt, ng, cl, ct in specs:
            idx_path = tmp / f"{label}.cvdx"
            print(f"[CVE] Building & evaluating {label} ({bt}, K={len(cl)}, G={ng}) ...")
            b_stats = build_cvdx_index(
                raw_bf16,
                idx_path,
                bound_type=bt,  # type: ignore[arg-type]
                num_clusters=len(cl),
                num_groups=ng if ng > 0 else 8,
                weight_dtype="bfloat16",
                ref_dtype="float32",
                precomputed_clusters=cl,
                precomputed_centroids=ct,
            )
            r = evaluate_cvdx_method(
                label, idx_path, b_stats, weights_f32, hidden_states, categories, ref_tokens, proc
            )
            print(
                f"  -> meta={r['index_metadata_bytes']/1e6:.2f} MB | "
                f"cand={r['candidate_fraction_mean']:.4f} (p95={r['candidate_fraction_p95']:.4f}) | "
                f"lat={r['head_latency_ms_mean']:.2f} ms | "
                f"match={r['greedy_match_pct']:.1f}% | viol={r['cert_violations']}"
            )
            results.append(r)
            idx_path.unlink(missing_ok=True)

        results.append(compute_offline_oracle(c1024, weights_f32, hidden_states, ref_tokens))

    peak_rss_mb = get_rss_mb(proc)
    total_runtime_s = time.perf_counter() - t_start

    # Evaluate falsification criteria
    dvc_methods = [r for r in results if r["method"].startswith(("E_", "F_", "G_", "H_"))]
    rand_ctrl = next(r for r in results if r["method"].startswith("Random_"))
    any_violation = any(r["cert_violations"] > 0 for r in dvc_methods)
    any_mismatch = any(r["greedy_match_pct"] < 100.0 for r in dvc_methods)
    best_dvc = min(dvc_methods, key=lambda r: r["candidate_fraction_mean"])
    high_cand_frac = best_dvc["candidate_fraction_mean"] > 0.50 or best_dvc["candidate_fraction_p95"] > 0.50
    beats_exhaustive_lat = best_dvc["head_latency_ms_mean"] < res_a["head_latency_ms_mean"]
    beats_blockwise_lat = best_dvc["head_latency_ms_mean"] < res_b["head_latency_ms_mean"]
    beats_random_ctrl = best_dvc["candidate_fraction_mean"] < (rand_ctrl["candidate_fraction_mean"] * 0.90)

    report = {
        "evidence_class": "LOCAL_MEASUREMENT",
        "git_commit": git_commit_sha(),
        "environment": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cpu_capability": (
                torch.backends.cpu.get_cpu_capability()
                if hasattr(torch.backends.cpu, "get_cpu_capability")
                else "unknown"
            ),
            "total_ram_bytes": psutil.virtual_memory().total,
        },
        "model": {
            "path": str(SAFETENSORS_PATH.relative_to(REPO_ROOT)),
            "safetensors_sha256": weights_sha256,
            "tensor": "model.embed_tokens.weight (tied lm_head)",
            "shape": [vocab_size, hidden_dim],
            "dtype": "bfloat16",
            "raw_bytes": int(raw_bf16.nbytes),
        },
        "generation_stats": gen_stats,
        "results": results,
        "falsification_summary": {
            "best_dvc_method": best_dvc["method"],
            "best_dvc_cand_frac_mean": best_dvc["candidate_fraction_mean"],
            "best_dvc_cand_frac_p95": best_dvc["candidate_fraction_p95"],
            "any_cert_violation": any_violation,
            "any_greedy_mismatch": any_mismatch,
            "cand_frac_exceeds_0_50": high_cand_frac,
            "beats_exhaustive_ram_latency": beats_exhaustive_lat,
            "beats_blockwise_ssd_latency": beats_blockwise_lat,
            "clearly_beats_random_control": beats_random_ctrl,
        },
        "peak_process_rss_mb_end": peak_rss_mb,
        "total_runtime_s": total_runtime_s,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[CVE] Saved report to {REPORT_PATH} in {total_runtime_s:.1f}s")


if __name__ == "__main__":
    main()
