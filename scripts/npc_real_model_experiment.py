"""Real-model NPC experiment on Qwen2.5-0.5B selected projections.

Classification: REAL SELECTED-PROJECTION EXPERIMENT, NOT whole-model conversion.
Measures activation error, serialized bytes, and latency for factorized
replacements of real transformer projections using the hardware-aware NPC compiler.

No 32B claims. No compact deployment. Results labeled local measurement.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
torch.set_num_threads(1)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.npc import probe_hardware, search_projection  # noqa: E402
from src.npc.hardware_aware_compiler import _apply_graph  # noqa: E402

CHECKPOINT = Path("./models/qwen2.5-0.5b")
CALIBRATION = Path("./research/calibration.txt")
HELDOUT = Path("./research/heldout.txt")
OUTPUT = Path("./research/npc_real_model_run")
LAYERS = [0, 1, 2, 3]
ROLE = "k_proj"
SEQ_LEN = 64
SAMPLES = 8
SEED = 7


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

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    disk = sum(f.stat().st_size for f in shards)
    vm = psutil.virtual_memory()
    # Conservative heuristic: model fits in available RAM. FP16 model ~1GB for 494M params.
    required = max(2 * disk, 1 * 1024**3) + 256 * 1024**2
    if vm.available < required:
        print(f"WARNING: available {vm.available} < heuristic {required}; proceeding anyway (small model)")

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

    parents = [getattr(blocks[l], "self_attn") for l in LAYERS]
    originals = [getattr(p, ROLE) for p in parents]
    if any(not isinstance(o, torch.nn.Linear) for o in originals):
        raise ValueError("Selected modules must be dense torch.nn.Linear")

    weights = [o.weight.detach().cpu().numpy().astype(np.float32) for o in originals]
    if any(w.shape != weights[0].shape for w in weights):
        raise ValueError("Matrix family shape mismatch")

    def encode(t):
        return tokenizer(t, return_tensors="pt", truncation=True, max_length=SEQ_LEN)["input_ids"]

    cal_ids = [encode(t) for t in cal]
    held_ids = [encode(t) for t in held]
    if min(x.shape[-1] for x in cal_ids + held_ids) < 2:
        raise ValueError("Each text must tokenize to at least two tokens")
    if {tuple(x.flatten().tolist()) for x in cal_ids} & {tuple(x.flatten().tolist()) for x in held_ids}:
        raise ValueError("Tokenized calibration and held-out overlap")

    # Capture activations
    activations = [[] for _ in LAYERS]
    counts = [0] * len(LAYERS)

    def capture(i):
        def fn(module, inputs):
            a = inputs[0].detach().reshape(-1, weights[i].shape[1]).cpu().numpy()
            if counts[i] < SAMPLES * SEQ_LEN:
                remaining = SAMPLES * SEQ_LEN - counts[i]
                take = min(remaining, len(a))
                indices = rng.choice(len(a), take, replace=False)
                activations[i].append(a[indices].copy())
                counts[i] += take
        return fn

    hooks = [o.register_forward_pre_hook(capture(i)) for i, o in enumerate(originals)]
    try:
        with torch.inference_mode():
            for ids in cal_ids:
                model(ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    x_list = [np.concatenate(a, axis=0).T.copy() for a in activations]
    metadata["matrix_family"] = {
        "role": ROLE,
        "layer_indices": LAYERS,
        "shape": list(weights[0].shape),
        "calibration_vectors": counts,
    }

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

    # Dense family serialized bytes (as budget reference)
    dense_bytes = sum(w.nbytes for w in weights)
    metadata["dense_family_bytes"] = dense_bytes
    budget_bytes = dense_bytes

    # Score teacher perplexity on held-out
    def teacher_nll(ids):
        with torch.inference_mode():
            logits = model(ids, use_cache=False).logits
        logits = logits[0, :-1].float()
        labels = ids[0, 1:]
        logp = torch.log_softmax(logits, dim=-1)
        nll = -logp.gather(1, labels[:, None]).sum().item()
        return nll, labels.numel()

    teacher_nll_total = 0.0
    teacher_tokens = 0
    with torch.inference_mode():
        for ids in held_ids:
            nll, ntok = teacher_nll(ids)
            teacher_nll_total += nll
            teacher_tokens += ntok
    teacher_ppl = float(np.exp(teacher_nll_total / teacher_tokens))
    metadata["teacher_perplexity"] = teacher_ppl

    # Run NPC search per projection
    per_projection: dict[str, list] = {}
    for i, (w, x) in enumerate(zip(weights, x_list)):
        split = max(1, x.shape[1] // 2)
        X_cal = x[:, :split].astype(np.float32)
        X_sel = x[:, split:].astype(np.float32)

        cands = search_projection(w.astype(np.float32), X_cal, X_sel, hw, budget_bytes=budget_bytes)
        per_projection[f"layer_{LAYERS[i]}_{ROLE}"] = [
            {
                "name": c.name,
                "weights_bytes": c.weights_bytes,
                "activation_error": c.activation_error,
                "latency_us": c.latency_us,
                "workspace_bytes": c.workspace_bytes,
                "fit_seconds": c.fit_seconds,
            }
            for c in cands
        ]
        metadata.setdefault("npc_candidates", {})[f"layer_{LAYERS[i]}"] = per_projection[f"layer_{LAYERS[i]}_{ROLE}"]

    # Allocate: best error per layer under shared budget
    allocations = {}
    total_bytes = 0
    for lname, cands in per_projection.items():
        if not cands:
            continue
        best = min(cands, key=lambda c: c["activation_error"])
        allocations[lname] = best
        total_bytes += best["weights_bytes"]

    metadata["allocations"] = allocations
    metadata["total_allocated_bytes"] = total_bytes
    metadata["budget_bytes"] = budget_bytes
    metadata["within_budget"] = total_bytes <= budget_bytes

    # Replace each projection with best NPC candidate; measure KL + agreement
    results = {}
    for i, l in enumerate(LAYERS):
        lname = f"layer_{l}_{ROLE}"
        if lname not in allocations:
            continue

        X_cal = x_list[i][:, : x_list[i].shape[1] // 2].astype(np.float32)
        X_sel = x_list[i][:, x_list[i].shape[1] // 2:].astype(np.float32)
        cands_full = search_projection(weights[i].astype(np.float32), X_cal, X_sel, hw, budget_bytes=budget_bytes)
        best_obj = min(cands_full, key=lambda c: c.activation_error)

        class FactorLinear(torch.nn.Module):
            def __init__(self, graph):
                super().__init__()
                self.graph = graph

            def forward(self, x):
                shape = x.shape
                y = _apply_graph(self.graph, x.detach().reshape(-1, shape[-1]).numpy().T.astype(np.float32))
                y = torch.from_numpy(y.T.copy()).reshape(*shape[:-1], -1).to(x.dtype)
                return y if originals[i].bias is None else y + originals[i].bias

        fl = FactorLinear(best_obj.graph)
        parent = parents[i]
        setattr(parent, ROLE, fl.eval())

        kl_sum = 0.0
        agree_sum = 0
        token_sum = 0
        with torch.inference_mode():
            for ids in held_ids:
                # Converted model logits
                logits_conv = model(ids, use_cache=False).logits
                # Restore original for teacher
                setattr(parent, ROLE, originals[i])
                with torch.inference_mode():
                    logits_teach = model(ids, use_cache=False).logits
                setattr(parent, ROLE, fl.eval())

                lp_conv = torch.log_softmax(logits_conv[0, :-1], dim=-1)
                lp_teach = torch.log_softmax(logits_teach[0, :-1], dim=-1)
                labels = ids[0, 1:]
                kl = (lp_teach.exp() * (lp_teach - lp_conv)).sum().item()
                agree = (lp_teach.argmax(-1) == lp_conv.argmax(-1)).sum().item()
                kl_sum += kl
                agree_sum += agree
                token_sum += labels.numel()

        setattr(parent, ROLE, originals[i])

        results[lname] = {
            "candidate": best_obj.name,
            "weights_bytes": best_obj.weights_bytes,
            "activation_error": best_obj.activation_error,
            "latency_us": best_obj.latency_us,
            "kl_per_token": kl_sum / max(token_sum, 1),
            "argmax_agreement": agree_sum / max(token_sum, 1),
            "evaluation_tokens": token_sum,
        }

    metadata["results"] = results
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
    print(f"Completed selected-layer NPC experiment; report: {report_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
