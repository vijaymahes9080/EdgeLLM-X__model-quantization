param([Parameter(Mandatory=$true)][string]$Repo)
$ErrorActionPreference = 'Stop'
function Git-Checked {
  & git -C $Repo @args
  if ($LASTEXITCODE -ne 0) { throw "Git command failed: $args" }
}
$Repo = (Resolve-Path -LiteralPath $Repo).Path
$root = (Git-Checked rev-parse --show-toplevel)
if ((Resolve-Path -LiteralPath $root).Path -ne $Repo) { throw "Pass the actual checkout root." }
$remote = Git-Checked remote get-url origin
if ($remote -notmatch '^(https://github\.com/|git@github\.com:|ssh://git@github\.com/)vijaymahes9080/EdgeLLM-X__model-quantization(\.git)?/?$') { throw "Unexpected origin: review remote first." }
$status = Git-Checked status --porcelain
if ($status) { throw "Working tree is not clean. Preserve existing changes before running." }
$target = Join-Path $Repo 'research\npc_cno_toolkit'
if (Test-Path -LiteralPath $target) { throw "Target exists: no overwrite. Compare and integrate manually." }
$branch = "research/npc-cno-" + (Get-Date -Format 'yyyyMMdd-HHmmss')
Git-Checked fetch origin
Git-Checked switch -c $branch origin/main
if (Test-Path -LiteralPath $target) { throw "Target already exists on remote main; review manually." }
New-Item -ItemType Directory -Path $target | Out-Null
foreach ($folder in @('cno_edge_local','npc_edge')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $folder) -Destination $target -Recurse
}
foreach ($file in @('START_HERE.md','PUSH_MANUAL.md','MANIFEST.sha256')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $target
}
Git-Checked add -- research/npc_cno_toolkit
Git-Checked diff --cached --stat
if ((Read-Host 'Type PUSH to commit and push the staged research branch') -cne 'PUSH') { throw "Stopped for review; staged files retained on research branch." }
Git-Checked commit -m "Add CNO and NPC research toolkit with synthetic evidence"
Git-Checked push -u origin $branch
Git-Checked status --short
Git-Checked rev-parse HEAD
Write-Host "Uploaded branch $branch; main has not been changed."
