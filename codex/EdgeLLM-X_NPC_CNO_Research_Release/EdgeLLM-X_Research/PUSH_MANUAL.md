# Manual Git integration (only if automated script cannot be used)
Use a clean actual clone, validate origin and review current research and history first. Never turn off TLS verification. Do not overwrite pre-existing files. Use a new branch based on current origin/main:

```powershell
cd "D:\current project\quant"
git status --short
git remote -v
git fetch origin
git switch -c research/npc-cno origin/main
```
Stop if any command fails or if status is not clean. Ensure research/npc_cno_toolkit does not exist. Copy the two toolkit folders and START_HERE.md from the extracted archive into that **new** folder. Then:
```powershell
git add -- research/npc_cno_toolkit
git diff --cached --stat
git diff --cached --check
git commit -m "Add CNO and NPC research toolkit with synthetic evidence"
git push -u origin HEAD
git status --short
git rev-parse HEAD
```
Verify the pushed branch on GitHub. No force push, no main overwrite.
