# 02 — Citation Verification (Phase 2)

- **Database**: 196 unique papers in `research/stage_01/11_RESEARCH_PAPER_DATABASE.csv` (deduplicated from 203 raw records).
- **Separation of Evidence**:
  1. **Published Peer-Reviewed Results**: e.g., `AWQ` (MLSys 2024), `GPTQ` (ICLR 2023), `QuaRot` (NeurIPS 2024), `KIVI` (ICML 2024), `FlashAttention-2` (ICLR 2024), `T-MAC` (EuroSys 2025), `PowerInfer` (SOSP 2024).
  2. **Locally Measured Results**: Recorded exclusively in `research/stage_03/03_BASELINE_RESULTS.csv`–`10_PARETO_FRONTIER.csv` on `torch 2.14.1+cpu`.
  3. **Theoretical Estimates**: Roofline bounds and 7B–70B memory projections in `research/stage_02/14_PHYSICAL_FEASIBILITY_ANALYSIS.md`.
- **Flagged Contradictions**: Sub-4-bit PTQ papers report strong WikiText-2 PPL, whereas `arXiv:2501.03035` and `arXiv:2407.03211` show severe math and human-evaluated multilingual degradation.
