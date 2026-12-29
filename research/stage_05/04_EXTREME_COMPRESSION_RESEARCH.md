# 04 — Extreme Compression Research

- **Native Ultra-Low-Bit**: `BitNet b1.58 2B4T` (`arXiv:2504.12285`) achieves ~0.4 GB weight footprint and 2.37x–6.17x CPU speedup via `bitnet.cpp`, but requires pretraining from scratch.
- **Transformer-SSM Hybrids**: `Zamba` (`arXiv:2405.16712`) and `Mamba-2` (`arXiv:2405.21060`) eliminate KV-cache growth ($O(1)$ state).
- **Lossless Weight Compression**: `ZipNN` (`arXiv:2411.05239`) and `DFloat11` (`arXiv:2504.11651`) save 30–50% storage bit-exactly.
- **Limitation**: Sub-4-bit PTQ (`AQLM`, `QuIP#`) without LUT kernels (`T-MAC`, `BitBLAS`) adds dequantization overhead.
