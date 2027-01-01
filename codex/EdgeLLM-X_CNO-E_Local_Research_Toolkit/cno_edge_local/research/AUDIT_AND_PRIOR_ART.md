# EdgeLLM-X audit — evidence and limits

Research owner: Vijay Pradhap S (MAJI). Working branch: CNO-E standalone transfer package.
Public repository: https://github.com/vijaymahes9080/EdgeLLM-X__model-quantization

## Publicly inspected evidence
- Prior planning pass inspected the public main branch, README, experiment tracker and scripts/run_5_experiments_harness.py in GitHub. Observed HEAD afbb796acc11c9941aa686a01f2bd95945b75dda, 33 commits, AxiomWeave submodule, and a failing check indicator (cause not investigated).
- Tracker: research/studio/EXPERIMENT_TRACKER.csv. EXP-6 uses 16 mock layers, hidden dimension 2048, intermediate dimension 5632 and temporary weight files; sparse variant has 90% sparsity. Tracker 10.65 effective tok/s vs README 12.06. Neither is actual teacher-model generation. Other tests: 6 arithmetic tasks, synthetic random KV tensors, 8 retrieval queries. RL and NPU not run.
- Current cloud workspace has no repository checkout. The attempted HTTPS git ls-remote failed certificate validation; no security controls were bypassed. Full history, compression implementation, submodule and novelty audit remain incomplete. Do not merge this package into existing code blindly.

## Primary references
- ALBERT (2019): https://arxiv.org/abs/1909.11942 — parameter sharing designed into training.
- Universal Transformers (2018): https://arxiv.org/abs/1807.03819 — recurrent sharing across depth.
- HyperNetworks (2016): https://arxiv.org/abs/1609.09106 — weight generation.
- Tensorizing Neural Networks (2015): https://arxiv.org/abs/1509.06569 — tensor train compression.
- LoRA (2021): https://arxiv.org/abs/2106.09685 — low-rank adaptation, not equivalent to standalone compression.
- Basis Sharing (ICLR 2025): https://arxiv.org/abs/2410.03765 — joint shared basis and per-layer coefficients.
- CoSpaDi: https://arxiv.org/abs/2509.22075 — sparse group dictionary learning.
- DictLLM: https://jp4327.github.io/dictllm/ — activation-aware shared dictionary and sparse coefficients; low precision optional.
- Qwen2.5-32B config: https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/blob/main/config.json

CNO1 is a rank-one CP-style representation of stacked matrices. CNO2 is a sparse-core two-sided factorization related to Tucker. Neither is inherently novel. The hypothesis is that two-sided sharing with tiny layer programs has an advantage over one-sided sharing and independent SVD at equivalent storage and compute on pretrained models. This has not been tested here. The current benchmark does not reproduce Basis Sharing, CoSpaDi or DictLLM. Full papers and matching implementations must be reviewed before any novelty claim.

## Hardware audit
Cloud host: Linux x86-64, Intel Xeon Platinum 8573C, AVX2/FMA and AVX-512 flags visible, about 9.7 GiB total RAM, approximately 19 GiB free workspace storage at first inspection; Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, psutil 7.2.2. Torch, Transformers, safetensors and pytest absent. No checkpoint found at inspected workspace/cache locations, GPU/NPU and bandwidth not verified. Windows D: drive unmounted. No packages/checkpoints downloaded. Physical 2 GB target validation NOT RUN.
