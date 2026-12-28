param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$TheoArgs
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { "python" }
if (-not (Get-Command $python -ErrorAction SilentlyContinue)) {
    Write-Error "Python 3.10+ is required. Install Python from https://www.python.org/downloads/ and re-run .\start.ps1"
    exit 1
}

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment in .venv..."
    & $python -m venv .venv
    Write-Host "Installing dependencies..."
    & .\.venv\Scripts\pip.exe install --upgrade pip -q
    & .\.venv\Scripts\pip.exe install -r requirements.txt -q
}

& .\.venv\Scripts\python.exe -m src.main @TheoArgs
