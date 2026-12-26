param(
    [string]$Out = "results_fuzzy"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }

Write-Host "== Step 1: download XJTU-SY + PRONOSTIA on Modal and extract per-snapshot features"
& $py -m modal run modal_step1.py --out $Out
if ($LASTEXITCODE -ne 0) { throw "modal run failed" }

Write-Host "== Done. Send back: $Out\bearing_summary.csv, $Out\rms_XJTU-SY.png, $Out\rms_PRONOSTIA.png"
