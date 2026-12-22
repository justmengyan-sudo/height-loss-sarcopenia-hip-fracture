<#
.SYNOPSIS
    One-click end-to-end reproduction script for the CHARLS 2011-2023 Osteosarcopenia & Hip Fracture Study.

.DESCRIPTION
    Sequentially executes scripts 01 through 06 plus 08_export_figure1_editable_pptx.py from raw CHARLS archives, regenerating:
    - Cleaned analytic cohorts (data/*.csv; primary age >=60 N = 5,479 / 175 fractures, plus auxiliary cohorts)
    - All 11 manuscript & supplementary CSV tables (tables/*.csv) + ALL_MANUSCRIPT_TABLES_CHARLS_2011_2023.xlsx
    - All 7 publication-grade figure pairs (14 files: figures/*.png & figures/*.pdf, including dual-cohort Figure 1)

.EXAMPLE
    .\run_all.ps1
    .\run_all.ps1 -PythonExe "C:\Path\To\python.exe"
#>
param(
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$ProjDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ScriptsDir = Join-Path $ProjDir "scripts"
$LogFile = Join-Path $ProjDir "reproduction_log.txt"

if (-not (Test-Path $PythonExe)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) {
        $PythonExe = $cmd.Source
    } else {
        throw "Python executable not found at '$PythonExe' and 'python' is not on PATH."
    }
}

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$header = @(
    "======================================================================",
    "CHARLS 2011-2023 Osteosarcopenia Study - Full Reproduction Pipeline",
    "Started : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
    "Python  : $PythonExe",
    "Project : $ProjDir",
    "======================================================================"
)
$header | Tee-Object -FilePath $LogFile

$steps = @(
    "01_clean_and_build_cohort.py",
    "02_primary_cox_competing_risk.py",
    "03_cumulative_and_secondary.py",
    "04_subgroups_and_sensitivity.py",
    "05_prediction_iecv_and_ml.py",
    "06_compile_outputs.py",
    "08_export_figure1_editable_pptx.py"
)

foreach ($s in $steps) {
    $scriptPath = Join-Path $ScriptsDir $s
    $stepBanner = "`n>>> Running $s ..."
    $stepBanner | Tee-Object -FilePath $LogFile -Append
    & $PythonExe $scriptPath 2>&1 | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed with exit code ${LASTEXITCODE}: $s"
    }
}

# Final output completeness verification
$expectedTables = @(
    "Table1_Baseline_Characteristics.csv",
    "Table2_Primary_HipFracture_Cox_FineGray.csv",
    "Table3_Cumulative_Exposure_and_Secondary_Outcomes.csv",
    "Table_Subgroup_Analyses.csv",
    "TableS1a_Variable_Crosswalk.csv",
    "TableS1b_Included_vs_Excluded.csv",
    "TableS1c_Riley_EPV_Check.csv",
    "TableS2_Sensitivity_Analyses.csv",
    "TableS3_Exploratory_Subgroups_NonCausal.csv",
    "TableS4_Prediction_IECV_and_ML.csv",
    "TableS4b_Model_Delta_Uncertainty.csv",
    "ALL_MANUSCRIPT_TABLES_CHARLS_2011_2023.xlsx"
)
$expectedFigs = @(
    "Figure1_Study_Timeline_and_Flowchart",
    "Figure2_HipFracture_CIF_and_RCS",
    "Figure3_Secondary_Outcomes_Curves",
    "Figure4_Subgroup_Forest_Plot",
    "Figure5_Prediction_IECV_and_SHAP",
    "FigureS1_Sensitivity_Forest_Plot",
    "FigureS2_Unsupervised_Clusters_CIF"
)

$missing = @()
foreach ($t in $expectedTables) {
    $p = Join-Path (Join-Path $ProjDir "tables") $t
    if (-not (Test-Path $p) -or ((Get-Item $p).Length -eq 0)) { $missing += $p }
}
foreach ($f in $expectedFigs) {
    foreach ($ext in @(".png", ".pdf")) {
        $p = Join-Path (Join-Path $ProjDir "figures") ($f + $ext)
        if (-not (Test-Path $p) -or ((Get-Item $p).Length -eq 0)) { $missing += $p }
    }
}

$sw.Stop()
if ($missing.Count -gt 0) {
    $msg = "ERROR: Missing or empty expected outputs:`n" + ($missing -join "`n")
    $msg | Tee-Object -FilePath $LogFile -Append
    throw $msg
}

$footer = @(
    "",
    "======================================================================",
    "[PASS] All 11 CSV tables, 1 formatted Excel workbook, and 14 figure files",
    "       (7 PNG 600 DPI + 7 vector PDF) reproduced and verified.",
    "Elapsed : $([math]::Round($sw.Elapsed.TotalSeconds, 1)) seconds",
    "Finished: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
    "======================================================================"
)
$footer | Tee-Object -FilePath $LogFile -Append
