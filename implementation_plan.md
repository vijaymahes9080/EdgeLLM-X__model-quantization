# EdgeLLM-X NPC Pro-Max Experiment — Implementation Plan

## Goal Description

Complete the EdgeLLM-X NPC pro-max **real selected-projection experiment** on branch `feat/npc-promax-complete` (7 roles × 6 layers × 3 seeds = 126 combinations comparing NPC vs. independent SVD vs. direct-share baselines), populate Table 5 in `research/npc_results_tables.md` from measured `research/npc_promax_run/report.json`, evaluate the falsification criteria from `research/npc_architecture.md`, and complete the git commit/push/merge workflow.

> [!NOTE]
> **Classification**: Real selected-projection experiment only — NOT whole-model conversion, NOT 32B deployment, NOT compact runtime. No novelty claim is established without verification against ProcrustesGPT, Basis Sharing, and DictLLM.

---

## User Review Required

> [!IMPORTANT]
> **Git state discrepancy vs. prompt**
> - Local `feat/npc-promax-complete` is clean at `558dd0b` (matches `origin/feat/npc-promax-complete`).
> - `.gitignore` is **already committed** in `3df3d03` (not uncommitted).
> - Local `main` is at `3df3d03` (1 commit **ahead** of `origin/main` at `c4edab4`), not at `c4edab4`.

> [!WARNING]
> **Critical bugs found that will crash or invalidate results if run as-is**
> Running `python scripts/npc_promax_experiment.py` without fixing these first will crash on `float16` `pinv` and produce invalid byte/dominance numbers:
>
> **In `src/npc/hardware_aware_compiler.py`:**
> 1. `OpNode.param_bytes()` ignores `list[np.ndarray]` (`blocks`) and `self.children` (`seq`/`add`), reporting only **12 bytes** (3 integer metadata fields) for every `block` operator (confirmed in `research/npc_real_model_run/report.json`). This breaks budget checks, Pareto filtering, knapsack allocation, and SVD-vs-NPC dominance comparisons.
> 2. `_fit_lowrank()` scales `U_r` by `sqrt(S[:r])` but omits `sqrt(S[:r])` on `V_r`, distorting `U_r @ V_r.T`. It also builds an `n × n` covariance matrix (`4864 × 4864` float32 ≈ 95 MB) and runs `O(n³)` single-threaded `np.linalg.eigh` on `down_proj`.
> 3. `_apply_graph()` lacks `"seq"` and `"add"` branches (errors silently swallowed in `search_projection()`).
> 4. `_fit_graph()` for `"seq"` discards the fitted children and returns the original unfitted children.
> 5. `_fit_diag()` assumes square matrices (`m == n`), failing on non-square Qwen2.5-0.5B projections.
> 6. `search_projection()` assigns the same name `"lowrank_g1"` to all `lowrank` ranks (`r=2, 4, 8`).
> 7. `serialize_candidate()` / `deserialize_candidate()` omit `blocks` and `children` and ignore trailing raw bytes on deserialize.
>
> **In `scripts/npc_promax_experiment.py`:**
> 1. `direct_share_fit()` still crashes on `float16` activations (`TypeError: array type float16 is unsupported in linalg`) and computes the **sum** instead of the mean (missing `/ len(weights)` or exact weighted least squares `(sum_l W_l C_l) pinv(sum_l C_l)`).
> 2. SVD loop recomputes full `np.linalg.svd(W)` inside `for k in range(min(m, n), 0, -1):` with no early break.
> 3. Byte budget is set to `sum(w.nbytes for w in weights)` (6× single-layer dense bytes), allowing the SVD baseline to keep full rank (`~0` error) instead of a matched compressed budget.
> 4. `seed_rng` is unused (split is identical across all 3 seeds), `capture_activations()` runs 6× redundantly inside the layer loop, and RNG resets on every layer.
> 5. `score_perplexity_and_kl()` is called without `replacement=` (so KL/argmax columns remain empty) and lacks `.float()` before `log_softmax` in the replacement branch.
> 6. `save()` only runs at the very end (no incremental checkpointing), and the summary print can raise `AttributeError` when `agg()` returns `None`.

---

## Open Questions

> [!IMPORTANT]
> Please confirm before we begin editing/running:
> 1. **Fix bugs first (Recommended)?** Do you approve fixing the critical bugs in `src/npc/hardware_aware_compiler.py` and `scripts/npc_promax_experiment.py` (plus adding regression tests) before running the 126-combination experiment?
> 2. **Scope of `main` merge:** Should we proceed with merging `feat/npc-promax-complete` into local `main` (`3df3d03`) and pushing both `feat/npc-promax-complete` and `main` to `origin` after Table 5 is filled and verified?
> 3. **Falsification outcome handling:** If the measured results trigger a falsification criterion (e.g., independent SVD dominates NPC at matched bytes/quality, or quality/memory gate fails), should we still record the raw measured numbers in Table 5 and mark NPC as rejected/falsified per `research/npc_architecture.md`?
> 4. **Runtime budget:** With `direct_share_fit`, SVD hoisting, and redundant activation capture fixed, do you want the full 7 × 6 × 3 grid run in one pass with incremental saving to `research/npc_promax_run/report.json`?

---

## Proposed Execution Plan

1. **Fix compiler core correctness** in `src/npc/hardware_aware_compiler.py`:
   - Correctly count `list[np.ndarray]` (`blocks`) and `children` in `OpNode.param_bytes()`.
   - Fix `sqrt(S[:r])` scaling in `_fit_lowrank()` and ensure safe handling of large/rank-deficient covariance matrices.
   - Support `"seq"` and `"add"` in `_apply_graph()` and preserve fitted children in `_fit_graph()`.
   - Guard/fix `_fit_diag()` for non-square matrices.
   - Disambiguate `lowrank` candidate names by rank.
   - Fix `serialize_candidate()` / `deserialize_candidate()` to preserve `blocks` and `children` without dropping raw bytes.
2. **Fix experiment harness** in `scripts/npc_promax_experiment.py`:
   - Cast activations to `float32` and use exact weighted least squares (or mean) in `direct_share_fit()`.
   - Hoist `np.linalg.svd(W)` out of the `k` loop and match `budget_bytes` to a single-layer dense byte budget.
   - Wire `seed_rng` so the 3 seeds produce independent splits, move `capture_activations()` outside the layer loop, and avoid resetting RNG per layer.
   - Populate `replacement=` in `score_perplexity_and_kl()` (with `.float()` before `log_softmax`).
   - Add incremental `save()` per role/layer and guard summary printing against `None`.
3. **Add regression tests** in `tests/test_npc_compiler.py` covering `block` `param_bytes()`, `lowrank` reconstruction scaling, `seq`/`add` apply & fit, non-square `_fit_diag()`, serialization round-trip, and `direct_share_fit()`.
4. **Run verification & experiment**:
   - Run `python -m pytest -q` (expect all existing 51 tests + new regression tests to pass).
   - Run `python scripts/npc_promax_experiment.py` from `D:\current project\quant` to produce `research/npc_promax_run/report.json` (verifying peak physical memory `< 2,048 MB`).
5. **Update research tables**:
   - Fill Table 5 in `research/npc_results_tables.md` with measured values from `research/npc_promax_run/report.json` and evaluate every falsification criterion from `research/npc_architecture.md`.
   - Update Table 8 to reflect that `research/npc_implementation_roadmap.md` exists.
6. **Commit, push, and merge**:
   - Commit on `feat/npc-promax-complete` (`feat(npc): complete pro-max results`) and push `origin feat/npc-promax-complete`.
   - Checkout `main`, merge `feat/npc-promax-complete`, and push `origin main`.
   - Produce `walkthrough.md` summarizing changes, test results, measured numbers, and falsification verdict.

---

## Verification Plan

### Automated Tests
```powershell
python -m pytest tests/test_npc_compiler.py -q
python -m pytest -q
```

### Experiment Execution & Validation
```powershell
python scripts/npc_promax_experiment.py
```
Verify:
- `research/npc_promax_run/report.json` exists and covers all 7 roles × 6 layers × 3 seeds = 126 combinations.
- No `block` operator reports `12` bytes for `weights_bytes`.
- `direct_share_fit` runs without `float16` `TypeError` and returns a weighted average (not sum).
- Peak physical RSS stays `< 2,048 MB`.
- Table 5 numbers match `report.json` verbatim.
- Falsification checks from `research/npc_architecture.md` are explicitly evaluated and reported.
