param(
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$Calibration,
    [Parameter(Mandatory=$true)][string]$Heldout,
    [string]$Project = "D:\current project\quant",
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $Project -PathType Container)) { throw "Project not found" }
foreach ($path in @($Checkpoint,$Calibration,$Heldout)) {
  if (-not (Test-Path -LiteralPath $path)) { throw "Missing local input: $path" }
}
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
Push-Location $PSScriptRoot
try {
  & $Python -m unittest discover -s tests -v
  if ($LASTEXITCODE -ne 0) { throw "Tests failed; stopping" }
  & "$PSScriptRoot\AUDIT_LOCAL.ps1" -Project $Project -Output "$PSScriptRoot\research\audit_$stamp.json"
  & $Python run_real_model.py --checkpoint $Checkpoint --calibration $Calibration --heldout $Heldout --output "research\local_$stamp"
  if ($LASTEXITCODE -ne 0) { throw "Real experiment failed; check error and report.json if created" }
} finally {
  Pop-Location
}
