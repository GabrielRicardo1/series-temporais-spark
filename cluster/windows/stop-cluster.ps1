# Stops only the processes started by start-cluster.ps1 (process tree of each saved PID).
param([string]$StateDir = "$env:LOCALAPPDATA\spark-cluster")

$pidFile = Join-Path $StateDir "pids.json"
if (-not (Test-Path $pidFile)) { "No cluster running (no $pidFile)."; return }

$procs = Get-Content $pidFile -Raw | ConvertFrom-Json
foreach ($p in $procs.PSObject.Properties) {
    taskkill /T /F /PID $p.Value 2>$null | Out-Null
    "stopped $($p.Name) (pid $($p.Value))"
}
Remove-Item $pidFile
