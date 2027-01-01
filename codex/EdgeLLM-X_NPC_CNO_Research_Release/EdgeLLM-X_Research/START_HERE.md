# EdgeLLM-X — CNO + NPC research release
Owner: Vijay Pradhap S (MAJI).

1. Extract into a new staging directory, not over the existing repository.
2. Run tests in each toolkit using the commands below. Existing Python/NumPy/SciPy required; no automatic installations.
3. Run `PUSH_RESEARCH.ps1` only after reviewing the contents. It copies new files into `research/npc_cno_toolkit` within an existing clean Git checkout, creates a new research branch, stages only the new directory, commits and pushes. It does not change main, overwrite existing directories, force push, or alter Git security. Authentication must already be configured.
4. Review branch, open pull request and merge only after independent review.

```powershell
cd "D:\current project\quant\staging\EdgeLLM-X_Research"
cd cno_edge_local
python -m unittest discover -s tests -v
cd ..\npc_edge
python -m unittest discover -s tests -v
cd ..
powershell -NoProfile -File .\PUSH_RESEARCH.ps1 -Repo "D:\current project\quant"
```
If quant is not the checkout root, pass the actual repository directory. If script execution is blocked, use the manual commands in PUSH_MANUAL.md or request your administrator's assistance; do not disable security settings.

## Evidence
CNO: earlier synthetic research and tests. NPC: 36 synthetic selections (3 seeds, 2 fixtures, 3 byte budgets, 2 pools). At 1024-byte cap relative held-out activation error averages 0.2118 fixed vs 0.0152 mixed on a deliberately structured fixture. On random dense matrices both averages 0.8711. At 4096 bytes dense averages 0.5874 for both. Strong negative control: this method is not a general dense compressor. Component microbench latencies are local reference calls, not text generation. No real checkpoint runs or 2GB target performance demonstrated.

The repository public HEAD was previously inspected but current revision not refreshed; local cloud Git HTTPS certificate verification fails. No Windows drive access, Git clone, remote commit or push has occurred. No secret files, checkpoints or installed dependencies included. Real runner has only command-line smoke checks, not actual end-to-end validation.
