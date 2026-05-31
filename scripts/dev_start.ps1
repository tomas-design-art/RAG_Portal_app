# scripts/dev_start.ps1
# 開発用：API（FastAPI/Uvicorn）+ Next.js を同時起動する。
# 使い方:
#   pwsh -File scripts/dev_start.ps1
# 停止: Ctrl+C で両方終了。

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

Write-Host "[1/2] Starting FastAPI on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$py = Join-Path $root "env\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$api = Start-Process -PassThru -WorkingDirectory $root -FilePath $py `
    -ArgumentList "-m","uvicorn","api.main:app","--host","127.0.0.1","--port","8000"

Start-Sleep -Seconds 3

Write-Host "[2/2] Starting Next.js on http://127.0.0.1:3000 ..." -ForegroundColor Cyan
$fe = Start-Process -PassThru -WorkingDirectory (Join-Path $root "frontend") `
    -FilePath "npm" -ArgumentList "run","dev"

Write-Host ""
Write-Host "Both services started:" -ForegroundColor Green
Write-Host "  API:      http://127.0.0.1:8000  (docs: /docs)" -ForegroundColor Green
Write-Host "  Frontend: http://127.0.0.1:3000" -ForegroundColor Green
Write-Host ""
Write-Host "Press Ctrl+C to stop." -ForegroundColor Yellow

try {
    Wait-Process -Id $api.Id, $fe.Id
} finally {
    if (-not $api.HasExited) { Stop-Process -Id $api.Id -Force -ErrorAction SilentlyContinue }
    if (-not $fe.HasExited)  { Stop-Process -Id $fe.Id  -Force -ErrorAction SilentlyContinue }
}
