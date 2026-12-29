# 02 — Research Methodology (RISK Framework)

## 1. The RISK Methodology
Stage 01 of **EDGE-LLM-X** follows a four-phase **RISK** scientific methodology:
1. **R — Research**: Systematic collection of primary peer-reviewed papers (NeurIPS, ICML, ICLR, ACL, EMNLP, MLSys, ASPLOS, ISCA, SOSP, EuroSys, OSDI) and recent arXiv preprints (2023–2026), alongside official open-source implementations.
2. **I — Investigation**: Deep examination of mathematical foundations, algorithmic mechanics, hardware-level execution (Roofline, memory traffic, kernel availability), and failure modes (outlier sensitivity, reasoning collapse, thermal throttling).
3. **S — Synthesis**: Cross-domain comparison identifying complementary stacks (e.g., GQA + 4-bit AWQ + KIVI 2-bit KV + EAGLE-2 speculative decoding) versus conflicting combinations (e.g., unstructured sparsity + mobile NPU).
4. **K — Knowledge**: Structured, reproducible documentation with multi-level explanations (Simple English, Technical, Mathematical, Practical Example, Architecture Diagram, Pros/Cons) and a formal Scientific Quality Gate.

## 2. Tooling & Capability Audit
| Capability | Status | Tool / Approach Used |
| :--- | :--- | :--- |
| **Academic Literature Search** | Available | `search_web` across arXiv, OpenReview, ACL Anthology, ACM/IEEE, Semantic Scholar |
| **Parallel Domain Exploration** | Available | 6+ parallel `research` subagents partitioned by Domains A–F |
| **Data Deduplication & Validation** | Available | Python 3 (`build_paper_db.py`) for JSON extraction, arXiv/title deduplication, CSV & BibTeX generation |
| **Dedicated arXiv/S2 MCP** | Unavailable | Recorded; mitigated via `search_web` primary-source verification |
| **Live Hardware Benchmarking** | Out of Scope (Stage 01) | Deferred to Stage 02/03 after research approval |

## 3. 21-Field Paper Analysis & Quality Rules
Every paper in [11_RESEARCH_PAPER_DATABASE.csv](file:///d:/current%20project/quant/research/stage_01/11_RESEARCH_PAPER_DATABASE.csv) is structured with 21 standardized fields:
1. Title & Authors | 2. Publication Date & Venue | 3. DOI / arXiv ID | 4. Research Problem | 5. Proposed Methodology | 6. Mathematical Foundation | 7. Model Architecture | 8. Experimental Hardware | 9. Baseline Configuration | 10. Dataset & Metrics | 11. Reported Accuracy | 12. Reported Reasoning | 13. Memory Consumption | 14. Inference Speed | 15. Energy Consumption | 16. Advantages | 17. Limitations | 18. Reproducibility Status | 19. Implementation Availability | 20. Applicability to EDGE-LLM-X | 21. Confidence & Evidence Quality.

**Strict Scientific Integrity Rules**:
- Unreported metrics are explicitly marked `NOT REPORTED` (never inferred or fabricated).
- Author-reported benchmarks are distinguished from independent third-party benchmarks.
- Theoretical Roofline estimates are separated from empirical wall-clock measurements.
