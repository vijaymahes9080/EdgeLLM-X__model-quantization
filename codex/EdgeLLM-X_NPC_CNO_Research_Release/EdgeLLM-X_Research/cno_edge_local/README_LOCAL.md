# EdgeLLM-X CNO-E — local research continuation
Owner: Vijay Pradhap S (MAJI). Extract the ZIP into D:\current project\quant, keeping the contained cno_edge_local directory separate from the existing repository. No existing files are overwritten. Phase 1 source/results are included; the new local runner and scalable factorizer supplement them.

## Conversion machine vs target machine
A small original teacher checkpoint and full original model runtime must fit in conversion-machine RAM. The local runner is a selected-projection experiment, not an entire transformer conversion or compact deployment. It does not need cloud inference. It retains references to original weights for comparison and restoration. It intentionally rejects low available memory using a conservative file-size heuristic, not a guaranteed memory bound. Do not run on a physical 2 GB machine as a converter.

## Prerequisites
Python with NumPy, SciPy, psutil, PyTorch CPU, Transformers and safetensors. Only NumPy/SciPy code was exercised in cloud. PyTorch/Transformers were unavailable, and the PowerShell scripts were syntax-reviewed but not executed in Windows. Obtain a compatible local environment and an already-downloaded, trusted Hugging Face-format safetensors checkpoint (e.g. Qwen2.5-0.5B-Instruct). No model downloads, remote model code, internet inference or automatic installation are performed by this package.

Use two separate UTF-8 text files with at least two distinct nonempty lines each. Each line is a sample; obtain representative natural language calibration and held-out data, preferably larger and diverse. No content overlap. The runner checks exact text and truncated-token overlap only; it cannot detect semantic contamination. Data stays local. Do not include passwords or private information.

## Run from PowerShell
```powershell
cd "D:\current project\quant\cno_edge_local"
python -m unittest discover -s tests -v
.\RUN_LOCAL.ps1 -Checkpoint "D:\path\to\Qwen2.5-0.5B-Instruct" -Calibration "D:\path\to\calibration.txt" -Heldout "D:\path\to\heldout.txt"
```
Replace the three placeholders with actual accessible paths. The helper creates uniquely named research outputs under its own folder. If Windows blocks script execution, use the Python command below rather than changing security policy.
```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python run_real_model.py --checkpoint "D:\path\to\Qwen2.5-0.5B-Instruct" --calibration "D:\path\to\calibration.txt" --heldout "D:\path\to\heldout.txt" --output research\first_real_run --layers 0,1,2,3 --role k_proj --rank 8 --entries 12 --seed 7
```
Use new output directories for additional seeds (19, 43), repeat with v_proj, q_proj and other roles only after the first run is reviewed. Higher ranks and activation caps consume more CPU/RAM. Do not use overlapping data or choose variants by final test-set score.

## New code
- scalable.py: randomized shared basis estimation, efficient latent-space diagonal fitting, orthogonal-output sparse pursuit, generic one-sided comparator and weight-only independent SVD. Unlike Phase 1's joint L-BFGS diagonal fit, this CNO variant uses fixed shared bases fitted separately and may have worse diagonal accuracy. No dense Hessian/covariance or explicit large Kronecker design created; original checkpoint weights and calibration samples still needed. Sparse programs use local int32 indices on disk and Torch int64 indices at execution; the latter overhead is not counted in serialized file size.
- run_real_model.py: offline Hugging Face checkpoint loading, exact file hashes, selected projection replacement, teacher logit KL, token argmax agreement, held-out perplexity, optional greedy token diagnostic, sampled process/system memory, and error report. Saves only two shared-family representations, not full converted model. SVD and generic one-sided baseline use same byte cap as the sparse candidate, not exact equal bytes; original family bytes are measured separately. Biases are reused unmodified and excluded from projection payload comparisons. Generation uses no cache and is diagnostic, not deployment throughput. Perplexity gate is preliminary and insufficient to establish knowledge or reasoning.
- AUDIT_LOCAL.ps1: read-only CPU/GPU/OS/RAM/disk and relevant tracked path/history discovery; not full manual source audit, not SIMD or bandwidth measurement.
- RUN_LOCAL.ps1: local orchestration, tests and audit; leaves repo unmodified and stops on errors.

## Required evidence before scale-up
Run all 3 seeds and compare against original teacher, a byte-matched independent SVD and a generic one-sided dictionary. Reproduce published Basis Sharing and CoSpaDi/DictLLM before novelty claims. Test real dataset splits and confidence intervals. The 5% perplexity threshold in the runner is just a preliminary diagnostic; separately preregister reasoning and factual recall, storage and compute matched comparisons, and meaningful minimum sample sizes. If all gates pass, implement a whole-model patch with embeddings, attention, tokenizer, memory-bounded runtime and actual physical 2 GB test. Quantization baseline, full published methods, complete compressed model, energy and 32B text generation are NOT implemented/validated. This package is not a claim that the research goal has been achieved.

## Transfer evidence
Share research/local_<timestamp>/report.json and the audit JSON after reviewing for personal paths. Do not send your local model, training texts, credentials or raw prompts. Report records token IDs for generation diagnostic; remove those before sharing if sensitive.
