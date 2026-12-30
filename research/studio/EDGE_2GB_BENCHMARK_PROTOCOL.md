# EDGE-LLM-X — 2 GB Edge Benchmarking & Telemetry Protocol

## 1. Environment Isolation & Hard Memory Guardrails
- **Hard RSS Ceiling**: Enforce **1,200 MB cgroup RSS cap** across model runtime, KV cache, RAG engine, and PAL sandbox.
- **CPU & Cache**: Pin worker threads, lock CPU governor to `performance`, and flush OS page cache before every cold run.
- **Thermals**: Start short runs `< 50 °C` with `15 s` cooldown; measure **sustained tok/s after 30 minutes** at max ambient temperature.

## 2. Stage- & Operator-Level Profiling
- Separate **Prefill** (`100` prompt + `2` gen tokens) and **Decode** (`100` gen tokens; `8K` max-ctx for long-CoT KV stress). Exclude `3` warm-ups.
- Decompose per-token latency by operator (`Linear`, `SDPA`, `RMSNorm`, `Activation`, `RoPE`) + OPMASK scheduling tax (`call-usec` vs. `op-usec`) and CPU fallback penalties.
- **Roofline Sanity Check**: On 2 GB Cortex-A55 (`~6.2 GB/s` `Q4_K` saturation), real decode is `2.37–4.98 tok/s` vs. `10.3–12.7 tok/s` theoretical roofline.

## 3. Power & Energy Telemetry (`Tokens/Joule`)
- **Inline Power Meter**: 100 Hz external meter (e.g., FNIRSI FNB58), 3 alternating sessions.
- **Differential SoC Subtraction**: Five 2-min runs at 100 ms sampling:
  $$\Delta P_{\text{acc}} = (P_{\text{sock}} - P_{\text{cpu}}) - \overline{P}_{\text{acc,idle}}$$

## 4. End-to-End Subsystem Stress Tests & Statistical Rigor
- Track Peak RSS, cold-cache SQLite FTS5 + 1-bit `sqlite-vec` RRF p50/p95 latency (`<= 20 ms` target, `> 100 ms` reject), and GSM8K/MATH-500 accuracy.
- Run **10 process-isolated trials** with shuffled order; report **CV** and **two-sided 95% Student-$t$ confidence intervals**.
