# 05 — Reasoning Recovery Research

- **Intrinsic Recovery**: Sensitivity-guided mixed precision (`Stage 03`: -15.4% MSE vs. INT4) + **Step-Aligned LoRA Restoration** (`arXiv:2501.03035`, 300–500 traces, 3–5 min) + **PM-KVQ** (`arXiv:2505.21206`).
- **System-Assisted Reasoning**: `TokenSkip` (`arXiv:2502.12067`, -40% CoT tokens) + `PAL` local Python interpreter (`arXiv:2211.10435`).
- **Rule**: Never conflate `PAL`/RAG system gains with restored intrinsic neural reasoning.
