[CmdletBinding()]
param(
    [ValidateSet('install', 'smoke', 'gui', 'validate', 'record', 'aspire', 'vla-probe', 'vla')][string]$Mode = 'gui',
    [ValidateRange(1, 1000)][int]$Episodes = 1,
    [switch]$Gui,
    [ValidateSet('top', 'oblique')][string]$View = 'top',
    [string]$VlaSetup,
    [ValidateRange(0, 2147482647)][int]$Seed = 42,
    [string]$OutputDir
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$cache = Join-Path $project '.cache\isaac'
$sim = Join-Path $cache 'sim'
$python = Join-Path $sim 'python.bat'
if (-not (Test-Path -LiteralPath (Join-Path $cache 'isaac-sim.ready'))) {
    throw 'Isaac Sim download has not been verified yet.'
}

# Keep the simulator's Python 3.11 separate from the real robot's Python 3.10.
# python.bat uses kit.exe so the NVIDIA driver's Kit application profile applies.
Remove-Item Env:PYTHONEXE -ErrorAction SilentlyContinue
$env:ISAACSIM_PATH = $sim
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$env:PRIVACY_CONSENT = '0'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:PIP_NO_CACHE_DIR = '1'
$buildTemp = Join-Path $cache 'tmp'
New-Item -ItemType Directory -Path $buildTemp -Force | Out-Null
$env:TEMP = $buildTemp
$env:TMP = $buildTemp
$env:PYTHONPATH = (@(
    (Join-Path $sim 'exts\omni.isaac.ml_archive\pip_prebundle')
    (Get-ChildItem -LiteralPath (Join-Path $sim 'extscache') -Directory -Filter 'omni.kit.pip_archive-*' |
        ForEach-Object { Join-Path $_.FullName 'pip_prebundle' })
) | Where-Object { Test-Path -LiteralPath $_ }) -join ';'

function Invoke-IsaacPython {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Isaac Python exited with code $LASTEXITCODE." }
}

Set-Location -LiteralPath $project
if ($Mode -eq 'install') {
    Invoke-IsaacPython -c "import sys, importlib.metadata as m; print(sys.version); print('Torch:',m.version('torch')); assert sys.version_info[:2] == (3,11) and m.version('torch') == '2.7.0+cu128'"
    $wheels = Join-Path $cache 'wheels'
    Invoke-IsaacPython -m pip install --no-index --find-links $wheels setuptools==80.10.2 wheel toml
    Invoke-IsaacPython -m pip install --no-index --find-links $wheels --no-build-isolation `
        --constraint (Join-Path $project 'configs\isaac_constraints.txt') `
        (Join-Path $cache 'isaaclab-2.3.0-cp311-none-win_amd64.whl') `
        -e (Join-Path $cache 'lab-git\source\isaaclab_assets') `
        -e (Join-Path $cache 'lab-git\source\isaaclab_tasks') `
        -e (Join-Path $cache 'leisaac-git\source\leisaac')
    Invoke-IsaacPython -c "import importlib.metadata as m; print({p:m.version(p) for p in ('isaaclab','isaaclab_assets','isaaclab_tasks','leisaac','torch')})"
    exit 0
}

$runnerArgs = @((Join-Path $project 'scripts\run_leisaac_pick_place.py'), '--device', 'cuda:0', '--graphics-api', 'd3d12')
$runnerArgs += @('--camera-view', $View)
if ($VlaSetup) {
    if ($Mode -notin @('vla', 'vla-probe')) { throw 'Use -VlaSetup with vla or vla-probe.' }
    $runnerArgs += @('--vla-setup', (Resolve-Path -LiteralPath $VlaSetup).Path)
}
if ($Mode -eq 'gui' -or $Gui) { $runnerArgs += '--gui' }
if ($Mode -in @('validate', 'record', 'aspire', 'vla-probe', 'vla')) { $runnerArgs += @('--task', $Mode, '--episodes', $Episodes) }
$runnerArgs += @('--seed', $Seed)
if (!$OutputDir) {
    $OutputDir = if ($Mode -eq 'aspire') {
        Join-Path (Split-Path -Parent $project) 'nvidia-aspire\runs\sim'
    } else {
        Join-Path $project 'outputs\sim'
    }
}
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$resultFile = Join-Path $OutputDir ('isaac-run-' + [guid]::NewGuid().ToString('N') + '.json')
$runnerArgs += @('--result-file', $resultFile)
Invoke-IsaacPython @runnerArgs
if (-not (Test-Path -LiteralPath $resultFile)) { throw 'Isaac exited before producing a run result. Check the runtime log.' }
$result = Get-Content -LiteralPath $resultFile -Raw | ConvertFrom-Json
if (-not $result.success) { throw ('Isaac scene failed: ' + $result.error) }
