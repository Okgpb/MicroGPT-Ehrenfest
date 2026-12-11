$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
python -u -m phase3.run_phase3 --mode formal --device cuda --stage all --no-report
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -u -m phase3.verify --mode formal --phase2-archive phase2/results/formal
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -u -m phase3.run_phase3 --mode formal --stage report
exit $LASTEXITCODE
