# 16 — Experiment Design

## 1. Controlled Benchmark Protocol
- **Hardware Targets**: Laptop (16 GB Apple Silicon / x86), Android Flagship (12 GB), Raspberry Pi 5 (8 GB), NVIDIA Jetson Orin.
- **Models**: Qwen2.5-1.5B/7B, Llama-3.2-3B, DeepSeek-R1-Distill-Qwen-7B, BitNet-b1.58-2B4T.
- **Metrics**:
  - **Quality**: WikiText-2 PPL, MMLU, GSM8K, MATH-500, HumanEval+.
  - **Performance**: TTFT (ms), sustained decode TPOT (tok/s over 10 consecutive turns, not burst), peak RAM/VRAM (GB), Energy (J/token).
- **Controls**: Fixed prompt set, fixed random seed, ambient temperature logged, sustained-load thermal equilibrium enforced.
