# Local continuation package

Start with **README_LOCAL.md** for the real-model runner. The original Phase 1 README below describes the separately verified synthetic prototype.

# EdgeLLM-X — CNO-E initial research package
Standalone proof of concept for MAJI (Vijay Pradhap S), created in an authorized cloud scratch workspace. Extract the ZIP in `D:\current project\quant` as a separate `cno_edge_transfer` folder. It does NOT replace any existing EdgeLLM-X files or submodule. Compare with the local repository before integrating.

## Run on Windows (PowerShell)

```powershell
cd "D:\current project\quant\cno_edge_transfer"
python -m unittest discover -s tests -v
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python benchmark.py --output research/local_results
python -m cno_edge budget
python -m cno_edge inventory "D:\path\to\local\checkpoint"
```

The last command is optional and only reads local safetensors JSON headers (not weights). NumPy and SciPy are required. If missing, review requirements.txt and install from the official package registry yourself or authorize that separately. The included cloud benchmark used NumPy 2.3.5 and SciPy 1.17.0. No other packages required for this proof of concept.

## What is implemented
- Shared diagonal CP-style factorization with activation-aware joint optimization.
- Shared two-sided sparse core with greedy activation-aware fitting.
- Independent activation-weighted SVD and direct sharing baselines.
- Direct small-matrix inference, serialized size accounting, round-trip validation.
- Shape inventory for local safetensors files, Qwen theoretical budget calculator.
- Three-seed synthetic benchmark, explicit negative controls, 12 tests.

## Evidence
See research/INITIAL_REPORT.md, research/results/summary.json, raw synthetic_results.csv, subspace_diagnostics.json, test_log.txt and benchmark_log.txt. All results are synthetic components or theoretical calculations, not real text generation. The benchmark uses actual archive byte caps, not matching exact sizes or measured compute. Operators store FP32; the Qwen calculator assumes theoretical FP16 storage, which is not implemented by this prototype. CNO1 uses dense covariance matrices and CNO2 materializes a calibration design matrix; both are **small-family prototype fitters**, not a scalable 32B converter. Archive parser is for trusted research artifacts, not security-hardened hostile-file ingestion.

## Next stage
Local source audit incl. AxiomWeave and previous factorization, baseline reproduction (Basis Sharing/CoSpaDi/DictLLM), local real checkpoint + Torch/Transformers, scalable fitting, selected layer replacement and teacher-logit evaluation. Stop if quality fails. Whole-model conversion, embedding conversion, production CPU inference, physical system RAM, energy measurements, and complete 32B generation are NOT implemented or tested. No claims of novelty or preserved 32B accuracy.
