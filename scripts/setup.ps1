[CmdletBinding()]
param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$venvPath = Join-Path $projectRoot ".venv"
$venvPython = Join-Path $venvPath "Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    & $Python -m venv $venvPath
    if ($LASTEXITCODE -ne 0) {
        throw "Virtual environment creation failed."
    }
}

function Invoke-ProjectPython {
    param([string[]]$Arguments)
    & $venvPython @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: python $($Arguments -join ' ')"
    }
}

Invoke-ProjectPython -Arguments @("-m", "pip", "install", "--upgrade", "pip")
Invoke-ProjectPython -Arguments @("-m", "pip", "install", "-r", (Join-Path $projectRoot "requirements-cuda124.txt"))
Invoke-ProjectPython -Arguments @((Join-Path $projectRoot "scripts\verify_environment.py"))

Write-Host "Setup complete. Activate the environment with: .\.venv\Scripts\Activate.ps1"
