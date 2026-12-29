# 18 — Risk and Failure Analysis

1. **Kernel Mismatch Risk**: Mixed-precision plan fails if target runtime only supports uniform `Q4_0`/`W4A16`. *Mitigation*: Kernel-constrained search space $\mathcal{B}(\mathcal{K}_{\text{isa}})$ + automatic `Q4_K_M` fallback.
2. **Thermal Throttling Risk**: Mobile/glasses drop 10–50% throughput under sustained load. *Mitigation*: Proactive DVFS/TDP cap + `TokenSkip` to shorten active decode duration.
3. **Speculative Misprediction Risk**: Low acceptance rate $\alpha < 0.5$ wastes memory bandwidth. *Mitigation*: Dynamic acceptance-rate monitor that disables speculation on-the-fly.
