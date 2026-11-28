# set-secret.ps1 - Store a secret in Windows Credential Manager via Python keyring.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\set-secret.ps1 -Name anthropic
# Compatible with Windows PowerShell 5.1 (no ?? operator, no ternary, ASCII only).
# The secret never touches the command line: Python prompts for it with getpass.

param(
    [Parameter(Mandatory=$true)]
    [string]$Name
)

$venvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Error "Venv not found at $venvPython. Run: python -m venv .venv"
    exit 1
}

$helper = Join-Path $PSScriptRoot "_set_secret.py"
if (-not (Test-Path $helper)) {
    Write-Error "Helper script not found at $helper"
    exit 1
}

& $venvPython $helper $Name
