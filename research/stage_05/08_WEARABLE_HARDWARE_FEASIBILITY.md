# 08 — Wearable & Smartwatch Hardware Feasibility

| Wearable Class | RAM / Storage | Power / Thermal | Feasible Offline AI Workload |
| :--- | :--- | :--- | :--- |
| **Smartwatch (WearOS/WatchOS)** | 1–2 GB RAM, 16–32 GB eMMC | 1–3 W TDP, 300–500 mAh | **Task-specific AI only** (100M–360M quantized; `HealthSLM-Bench`, `SensorLM`). Not full LLM. |
| **Smart Glasses (Meta-class)** | 2–4 GB RAM | 2–5 W TDP | On-device vision/wakeword + companion-phone/cloud offloading (`LLM-Glasses`). |
| **AR/VR Headset** | 8–12 GB LPDDR5 | 5–10 W TDP | 1.5B–3B 4-bit SLM + local RAG. |
