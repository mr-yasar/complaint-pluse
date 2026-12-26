# Complaint Pulse — One-Command Dual-Server Launcher (Ports 8000 & 8080)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$LogDir = Join-Path $Root "logs"
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

Write-Host "=== Complaint Pulse Launcher ===" -ForegroundColor Cyan

# 1. Kill stale listeners on ports 8000 and 8080
foreach ($port in @(8000, 8080)) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($conns) {
        foreach ($c in $conns) {
            try {
                Write-Host "Stopping stale PID $($c.OwningProcess) on port $port..."
                Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
            } catch {}
        }
    }
}
Start-Sleep -Milliseconds 600

# 2. Rebuild frontend/dist if src is newer than dist/index.html
$DistIndex = Join-Path $Root "frontend\dist\index.html"
$SrcDir = Join-Path $Root "frontend\src"
$NeedBuild = $false
if (-not (Test-Path $DistIndex)) {
    $NeedBuild = $true
} else {
    $DistTime = (Get-Item $DistIndex).LastWriteTimeUtc
    $Newer = Get-ChildItem -Path $SrcDir -Recurse -File | Where-Object { $_.LastWriteTimeUtc -gt $DistTime } | Select-Object -First 1
    if ($Newer) {
        $NeedBuild = $true
    }
}

if ($NeedBuild) {
    Write-Host "Rebuilding frontend/dist..." -ForegroundColor Yellow
    $env:Path = "C:\Program Files\nodejs;" + $env:Path
    Push-Location (Join-Path $Root "frontend")
    try {
        npx.cmd tsc --noEmit
        if ($LASTEXITCODE -ne 0) { throw "TypeScript check failed" }
        npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw "Vite build failed" }
    } finally {
        Pop-Location
    }
} else {
    Write-Host "frontend/dist is up to date." -ForegroundColor Green
}

# 3. Launch Backend (:8000) and NexoraMail (:8080) with dedicated logs
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$BackendLog = Join-Path $LogDir "backend_8000.log"
$BackendErr = Join-Path $LogDir "backend_8000.err.log"
$WebmailLog = Join-Path $LogDir "webmail_8080.log"
$WebmailErr = Join-Path $LogDir "webmail_8080.err.log"

Write-Host "Starting Complaint Pulse backend on http://127.0.0.1:8000 ..."
Start-Process -FilePath $Py `
    -ArgumentList @("scripts/run_complaint_pulse.py", "--host", "127.0.0.1", "--port", "8000", "--engine", "v2") `
    -WorkingDirectory $Root `
    -RedirectStandardOutput $BackendLog `
    -RedirectStandardError $BackendErr `
    -WindowStyle Hidden

Write-Host "Starting NexoraMail portal on http://127.0.0.1:8080 ..."
Start-Process -FilePath $Py `
    -ArgumentList @("webmail_portal.py") `
    -WorkingDirectory $Root `
    -RedirectStandardOutput $WebmailLog `
    -RedirectStandardError $WebmailErr `
    -WindowStyle Hidden

# 4. Poll both /health endpoints until HTTP 200
function Wait-Health($url, $name, $timeoutSec = 60) {
    $deadline = (Get-Date).AddSeconds($timeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 3
            if ($resp.StatusCode -eq 200) {
                Write-Host "[OK] $name healthy ($url)" -ForegroundColor Green
                return $true
            }
        } catch {}
        Start-Sleep -Milliseconds 800
    }
    throw "Timed out waiting for $name at $url"
}

Wait-Health "http://127.0.0.1:8000/health" "Complaint Pulse Backend" 90
Wait-Health "http://127.0.0.1:8080/health" "NexoraMail Portal" 20
Write-Host "Both servers are live and healthy!" -ForegroundColor Cyan
