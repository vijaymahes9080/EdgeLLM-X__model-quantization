param(
    [string]$Project = "D:\current project\quant",
    [Parameter(Mandatory=$true)][string]$Output
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $Project -PathType Container)) { throw "Project not found: $Project" }
if (Test-Path -LiteralPath $Output) { throw "Audit output exists: $Output" }
$os = Get-CimInstance Win32_OperatingSystem
$cpu = Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed
$gpu = Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion
$disk = Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3" | Select-Object DeviceID,Size,FreeSpace
$result = [ordered]@{
  timestamp = [DateTimeOffset]::Now.ToString("o")
  project = $Project
  os = $os.Caption
  physical_ram_bytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
  available_physical_kib = $os.FreePhysicalMemory
  cpu = @($cpu); gpu = @($gpu); disks = @($disk)
}
# Do not read .env, credentials, or unpublished file contents.
if (Get-Command git -ErrorAction SilentlyContinue) {
  $inside = & git -C $Project rev-parse --is-inside-work-tree 2>$null
  if ($LASTEXITCODE -eq 0 -and $inside -eq "true") {
    $result.commit = (& git -C $Project rev-parse HEAD)
    $result.branch = (& git -C $Project branch --show-current)
    $result.relevant_history = @(& git -C $Project log -100 --format="%h %ad %s" --date=iso-strict -- src research scripts tests)
    $result.matching_tracked_paths = @(& git -C $Project grep -l -i -E "shared.operator|dictionary|factorization|factorisation|hypernetwork|cross.layer|tensor.decomposition|EXP-6" -- src research scripts tests 2>$null)
  } else { $result.git_status = "No repository found at project root" }
}
$result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $Output -Encoding utf8
Write-Host "Local read-only audit saved to $Output"
