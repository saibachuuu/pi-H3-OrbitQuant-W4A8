$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$PidFile = Join-Path $RepoRoot "logs\server.pid"

if (-not (Test-Path $PidFile)) {
    Write-Output "No server.pid found."
    exit 0
}

$serverPid = (Get-Content $PidFile | Select-Object -First 1).Trim()
if ($serverPid -and (Get-Process -Id $serverPid -ErrorAction SilentlyContinue)) {
    Stop-Process -Id $serverPid -Force
    Write-Output "Stopped SM75 pi-H3 server (PID=$serverPid)."
} else {
    Write-Output "Process PID=$serverPid is not running."
}
Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
