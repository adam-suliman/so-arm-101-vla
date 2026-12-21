# Локальный запуск диагностических повторов в установленном Kit. Без доступа к оборудованию.
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$sim = (Resolve-Path ".cache\isaac\sim").Path
$env:ISAACSIM_PATH = $sim
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$env:PRIVACY_CONSENT = '0'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:TEMP = (Resolve-Path ".cache\isaac\tmp").Path
$env:TMP = $env:TEMP
$env:PYTHONPATH = (@(
    (Join-Path $sim 'exts\omni.isaac.ml_archive\pip_prebundle')
    (Get-ChildItem -LiteralPath (Join-Path $sim 'extscache') -Directory -Filter 'omni.kit.pip_archive-*' |
        ForEach-Object { Join-Path $_.FullName 'pip_prebundle' })
) | Where-Object { Test-Path -LiteralPath $_ }) -join ';'
if ($args.Count -gt 0 -and $args[0] -eq '--drives') {
    $options = @($args | Select-Object -Skip 1)
    & "$sim\python.bat" "scripts\replay_so101_drives.py" @options
} else {
    & "$sim\python.bat" "scripts\audit_vla_replay.py" @args
}
if ($LASTEXITCODE) { throw "Kit exit code $LASTEXITCODE" }
