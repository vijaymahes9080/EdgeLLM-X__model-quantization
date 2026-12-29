# 02 — Information-Theoretic Limits of Intelligence Compression

## 1. Simple English
Information theory tells us there is a hard limit to how much you can squeeze a file before you start losing real knowledge. You can compress *how* a model stores numbers (redundancy), but you cannot cram an entire encyclopedia into 100 megabytes without forgetting facts.

## 2. Mathematical Foundation
- **Rate-Distortion Theory**: $R(D) = \min_{p(\hat{w}|w): \mathbb{E}[d(w,\hat{w})] \le D} I(W; \hat{W})$. Below a critical bit-rate $R_{\min}$, distortion $D$ (reasoning/knowledge loss) rises sharply.
- **Minimum Description Length (MDL)**: Total intelligence description $= L(\text{Model}) + L(\text{Data} | \text{Model})$.
- **Intrinsic Dimensionality**: Task adaptation lies in a low-dimensional subspace (LoRA), whereas **factual knowledge** scales with parameter count.
- **Conclusion**: Identical general-knowledge equivalence on 512 MB smartwatch RAM is **theoretically infeasible** without externalizing facts to local storage/retrieval.
