# One-Click Reproducible Runner for ELSA (Waves 2-11, 2004-2024) External Validation Suite
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$py = "python"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$steps = @(
    "scripts\01_build_elsa_cohorts.py",
    "scripts\02_elsa_primary_secondary_sensitivity.py",
    "scripts\03_charls_to_elsa_external_prediction.py",
    "scripts\04_elsa_figures_and_summary.py"
)

$sw = [System.Diagnostics.Stopwatch]::StartNew()
foreach ($s in $steps) {
    Write-Host "`n========== Running $s ==========" -ForegroundColor Cyan
    & $py (Join-Path $scriptDir $s)
    if ($LASTEXITCODE -ne 0) { throw "Step $s failed with exit code $LASTEXITCODE" }
}
$sw.Stop()
Write-Host "`n[ALL ELSA VALIDATION STEPS PASSED] Total time: $([math]::Round($sw.Elapsed.TotalSeconds, 1)) s" -ForegroundColor Green
