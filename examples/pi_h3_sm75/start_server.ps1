param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8195,
    [int]$Gpu = 0,
    [string]$Python = "",
    [string]$Transformer = "",
    [string]$AudioVae = "",
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$LogDir = Join-Path $RepoRoot "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$PidFile = Join-Path $LogDir "server.pid"
if (Test-Path $PidFile) {
    $oldPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
    if ($oldPid -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)) {
        Write-Output "SM75 pi-H3 server is already running (PID=$oldPid). Run stop_server.ps1 first."
        exit 0
    }
}

if (-not $Python) {
    $comfyPy = Join-Path $env:USERPROFILE "Desktop\ComfyUI_windows_portable\python_embeded\python.exe"
    if (Test-Path $comfyPy) {
        $Python = $comfyPy
    } else {
        $Python = (Get-Command python).Source
    }
}

$ServerScript = Join-Path $PSScriptRoot "server.py"
$argList = @("-X", "utf8", "`"$ServerScript`"", "--host", $BindHost, "--port", $Port, "--gpu", $Gpu)
if ($OutDir) { $argList += @("--out-dir", "`"$OutDir`"") }
if ($Transformer) { $argList += @("--transformer", "`"$Transformer`"") }
if ($AudioVae) { $argList += @("--audio-vae", "`"$AudioVae`"") }

$OutLog = Join-Path $LogDir "server.out.log"
$ErrLog = Join-Path $LogDir "server.err.log"

$proc = Start-Process -FilePath $Python `
    -ArgumentList ($argList -join " ") `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $OutLog `
    -RedirectStandardError $ErrLog `
    -WindowStyle Hidden `
    -PassThru

Set-Content -Path $PidFile -Value $proc.Id -Encoding ascii

$healthUrl = "http://${BindHost}:${Port}/health"
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    if ($proc.HasExited) {
        Write-Error "Server exited prematurely (code=$($proc.ExitCode)). Check $ErrLog"
        exit 1
    }
    try {
        $resp = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        if ($resp.ok) {
            $ready = $true
            break
        }
    } catch { }
}

if (-not $ready) {
    Write-Warning "Server started (PID=$($proc.Id)) but /health did not respond within 15s. Check $OutLog / $ErrLog"
} else {
    Write-Output "SM75 pi-H3 server started in background: PID=$($proc.Id) URL=http://${BindHost}:${Port}"
    Write-Output "Logs: $OutLog | $ErrLog"
}
