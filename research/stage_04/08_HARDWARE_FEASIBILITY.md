# 08 — Hardware Feasibility (Phase 7)

On the audited host (`16.47 GB` RAM, `8.23 GB` available, CPU-only):
- **1B–3B (`Q4_K_M`)**: **Practically Usable** (0.8–2.5 GB).
- **7B (`Q4_K_M`)**: **Tightly Feasible** (~4.5 GB weights; leaves <3.5 GB for OS + KV cache).
- **14B (`Q4_K_M`)**: **Infeasible Resident** (~8.5 GB > `8.23 GB` available RAM); requires `mmap` / storage-backed streaming.
- **32B / 70B**: **Physically Infeasible** for interactive resident inference on this host.
