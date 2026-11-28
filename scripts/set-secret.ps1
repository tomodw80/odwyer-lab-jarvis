# set-secret.ps1 — Store a secret in Windows Credential Manager via Python keyring.
# Usage: powershell -File scripts\set-secret.ps1 -Name anthropic
# Compatible with Windows PowerShell 5.1 (no ?? operator, no ternary, ASCII only).

param(
    [Parameter(Mandatory=$true)]
    [string]$Name
)

$secure = Read-Host -Prompt "Enter secret value for '$Name'" -AsSecureString
$bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
$plain = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
[System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)

$venvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Error "Venv not found at $venvPython. Run: python -m venv .venv"
    exit 1
}

& $venvPython -c @"
import keyring, sys
keyring.set_password('jarvis', sys.argv[1], sys.argv[2])
print(f'Stored secret: jarvis/{sys.argv[1]}')
"@ $Name $plain

# Clear the plaintext from memory
$plain = $null
