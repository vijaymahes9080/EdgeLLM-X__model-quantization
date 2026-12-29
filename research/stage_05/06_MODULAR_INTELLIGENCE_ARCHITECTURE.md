# 06 — Modular Intelligence Architecture (Path B)

```mermaid
flowchart LR
    U["User Query"] --> SLM["Compact 0.5B-1.7B Neural Core (4-bit / 1.58-bit)"]
    SLM -->|"Facts"| RAG["Offline Flash Vector+BM25 Store"]
    SLM -->|"Math/Code"| PAL["Local Python / SymPy Sandbox"]
    SLM -->|"Verify"| VER["Deterministic Verifier"]
    RAG & PAL & VER --> OUT["Verified Offline Response"]
```
- **Simple English**: Instead of forcing one tiny brain to memorize everything and do mental math, we give a small, fast language model an offline encyclopedia (flash storage) and a calculator (local Python).
