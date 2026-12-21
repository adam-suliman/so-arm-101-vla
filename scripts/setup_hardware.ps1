[CmdletBinding()]
param([string]$Python = 'python')

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$venvDirectory = Join-Path $projectRoot '.venv'
$venvPython = Join-Path $venvDirectory 'Scripts\python.exe'

if (-not (Test-Path -LiteralPath $venvPython)) {
    & $Python -m venv --system-site-packages $venvDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project virtual environment.' }
}

# Reuse the working base Python packages; install additions only in this venv.
$env:PIP_CACHE_DIR = Join-Path $projectRoot '.cache\pip'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $venvPython -m pip install --disable-pip-version-check -r (Join-Path $projectRoot 'requirements-hardware.txt')
if ($LASTEXITCODE -ne 0) { throw 'Hardware dependency installation failed.' }

& $venvPython (Join-Path $PSScriptRoot 'so101.py') check
if ($LASTEXITCODE -ne 0) { throw 'Hardware software checks failed.' }
