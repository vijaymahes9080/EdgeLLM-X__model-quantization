# Initial synthetic protocol (written before benchmark execution)
- Fixtures: 8 layers, 32 x 32 matrices; synthetic shared diagonal, shared latent mixing, and independent dense matrices (negative control).
- Seeds 7, 19, 43. 96 calibration vectors/layer and 64 independent held-out vectors/layer, generated from separate RNG draws with identical per-layer distribution.
- Serialized budget caps 5,000 and 9,000 bytes, using uncompressed NPZ (includes archive headers). Compare each representation only at the same cap, not necessarily identical actual sizes. Report actual size; direct sharing/dense shown even if over budget; independent SVD picks largest feasible rank; CNO1 rank capped at 12; CNO2 uses fixed max rank 8 and max 12 entries per layer.
- CNO1: joint activation-aware L-BFGS, 300 iterations max. CNO2: joint SVD bases and activation-aware greedy sparse fitting.
- Per-seed component gate: serialized bytes <= cap, held-out normalized squared output error <= 0.05 and no worse than independent SVD at the cap (absolute tolerance 1e-9). Not a whole-model quality gate.
- Timing: CPU projection only, 20 warmups, median of 5 batches of 200 projections, one thread requested via BLAS environment. No tokens/sec or edge power claims.
- If a synthetic family fails, record it. No retraining or tuning based on held-out data. Advance to real-model analysis only following review and access to a pinned checkpoint and compatible runtime.
- Next real experiment: inspect available Qwen2.5-0.5B checkpoint; group matrix roles and measure activation-weighted error, replace select projections, evaluate separate held-out text and logits. No 32B claims from synthetic outcomes.
