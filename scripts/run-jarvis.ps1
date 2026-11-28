# run-jarvis.ps1 - Start the Jarvis desktop app (tray icon and main window).
# Usage: powershell -ExecutionPolicy Bypass -File scripts\run-jarvis.ps1 [-Background]
# Compatible with Windows PowerShell 5.1 (no ?? operator, no ternary, ASCII only).
#
#   (no switch)   runs in this console, so any startup error is printed here
#   -Background   starts without a console window and returns straight away
#
# The app starts the core as its own process and talks to it on 127.0.0.1 only.

param(
    [switch]$Background
)

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$pythonw = Join-Path $root ".venv\Scripts\pythonw.exe"

if (-not (Test-Path $python)) {
    Write-Error "Venv not found at $python. Run: python -m venv .venv"
    exit 1
}
if (-not (Test-Path (Join-Path $root "config.yaml"))) {
    Write-Error "config.yaml not found. Copy config.example.yaml to config.yaml first."
    exit 1
}

if ($Background) {
    $exe = $pythonw
    if (-not (Test-Path $exe)) {
        $exe = $python
    }
    Start-Process -FilePath $exe -ArgumentList "-m", "app" -WorkingDirectory $root
    Write-Host "Jarvis started. Look for the J in the system tray."
    exit 0
}

Write-Host "Starting Jarvis. Quit from the tray icon menu to stop it."
Push-Location $root
try {
    & $python -m app
    $code = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $code
