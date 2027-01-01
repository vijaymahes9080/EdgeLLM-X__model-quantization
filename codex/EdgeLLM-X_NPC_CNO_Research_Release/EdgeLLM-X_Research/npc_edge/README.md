# EdgeLLM-X Neural Program Compiler (NPC)
Research owner: Vijay Pradhap S (MAJI). CPU reference implementation; not a compact 32B LLM.

## Quick start (existing Python + NumPy)
From this folder:
```powershell
python -m unittest discover -s tests -v
python benchmark.py research/my_new_run
python run_real_model.py --help
```
Use a new results directory. Set OPENBLAS_NUM_THREADS=1 before benchmarking for comparable single-thread CPU timings. No automatic downloads. The real runner requires compatible locally installed PyTorch, Transformers, psutil and a small local HF safetensors decoder checkpoint. It is untested end-to-end here. Example:
```powershell
python run_real_model.py --checkpoint C:\models\small --calibration cal.txt --selection select.txt --test test.txt --layer 0 --role k_proj --budget 100000 --output research/real_run_01
```
Three disjoint newline-delimited prompt sets required. Reference compiler limits dimensions to 1024 by default, 2048 maximum; mixed calibration currently limited to 256 dimensions. This does not scale to 32B conversion. CPU reference programs are float32. Original bias is retained separately by the real runner, so projection payload excludes bias. Only selected projection is replaced; teacher remains in RAM and this runner is not a deployment memory test.

## Files
- npc/program.py: typed additive/serial IR, portable NPC1 bytes, shape validation, direct execution.
- npc/compiler.py: independent SVD, block, Kronecker, Monarch-style fits, fixed butterfly/block, activation-calibrated scaling variants, measured single-vector latency, Pareto filtering.
- benchmark.py: independent fit/select/test inputs, three seeds, structured and dense-negative fixtures.
- run_real_model.py: opt-in diagnostic real projection conversion and PPL/logit/next-token evaluation (not run here).
- tests/: operator, malformed package, round-trip and negative tests.
- research/: protocol, evidence, blank results, measured synthetic records.

NPC is a hypothesis about selecting heterogeneous executable graphs under actual byte and runtime constraints, not an assertion of new operator primitives. No actual novelty or 32B equivalence established.
