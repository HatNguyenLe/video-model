# Chay Video Model Manager tren may Windows (local) de chon/clone model va chuan bi dataset.
# Dung:  powershell -ExecutionPolicy Bypass -File scripts\run_local.ps1 [-Port 8000] [-NoBrowser]
# Luu y: buoc training can Linux + GPU NVIDIA + finetrainers (xem README).
param(
    [int]$Port = 8000,
    [switch]$NoBrowser
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $root ".env"

if (-not (Test-Path $envFile)) {
    $bytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $token = -join ($bytes | ForEach-Object { $_.ToString("x2") })
    Set-Content -Path $envFile -Encoding ASCII -Value @("ADMIN_TOKEN=$token", "HF_TOKEN=")
    Write-Host "Da tao $envFile voi ADMIN_TOKEN ngau nhien."
}

foreach ($line in Get-Content $envFile) {
    if ($line -match '^\s*([A-Za-z_]\w*)\s*=\s*(.*?)\s*$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process")
    }
}
if (-not $env:VM_DATA_DIR) { $env:VM_DATA_DIR = Join-Path $root "workspace" }
if (-not $env:FINETRAINERS_DIR) { $env:FINETRAINERS_DIR = Join-Path $root "third_party\finetrainers" }

& python -c "import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in ('fastapi', 'uvicorn', 'huggingface_hub', 'multipart')) else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Dang cai thu vien Python con thieu..."
    & python -m pip install -r (Join-Path $root "backend\requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "Khong cai duoc thu vien Python." }
}

$url = "http://127.0.0.1:$Port/"
if ($env:ADMIN_TOKEN) { $url += "#token=$([uri]::EscapeDataString($env:ADMIN_TOKEN))" }
Write-Host ""
Write-Host "Mo trinh duyet tai: $url"
Write-Host "Du lieu luu tai:    $env:VM_DATA_DIR"
Write-Host "Nhan Ctrl+C de dung server."
Write-Host ""
if (-not $NoBrowser) {
    Start-Job -ArgumentList $url -ScriptBlock { param($u) Start-Sleep 3; Start-Process $u } | Out-Null
}

Set-Location (Join-Path $root "backend")
& python -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port $Port
