# 19 — Architecture Diagrams

```mermaid
flowchart TB
    subgraph Profilers
        HW["Hardware Intelligence Engine (RAM, BW, ISA, NPU, TDP)"]
        MOD["Model Intelligence Engine (Hessian, Outliers, BI, Reasoning)"]
    end
    subgraph Optimizer
        PAR["Multi-Objective Pareto Optimizer (with Physical Constraints)"]
    end
    subgraph Execution_Stack
        PREC["Adaptive Mixed-Precision (W4/W8 + Q4_K_M Fallback)"]
        REAS["Reasoning Preservation (Step-LoRA + PM-KVQ + TokenSkip)"]
        ADAPT["Adaptive Execution (LayerSkip / EAGLE-2 + Guardrail)"]
        MEM["Memory Engine (Resident / Storage-Backed / Distributed)"]
        KERN["Kernel Engine (Marlin / MLX / T-MAC / bitnet.cpp / QNN)"]
    end
    HW --> PAR
    MOD --> PAR
    PAR --> PREC --> REAS --> ADAPT --> MEM --> KERN
```
