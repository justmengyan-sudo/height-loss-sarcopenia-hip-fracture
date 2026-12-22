from __future__ import annotations
import os
"""Step 6: Compile All Manuscript Tables into a Formatted Publication Excel Workbook
(Medical Three-Line Table Styling) and Generate a Reproducible Results Summary Markdown.
"""
import json
from pathlib import Path
import pandas as pd
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill

PROJ = Path(os.environ.get("STUDY_ROOT", Path(__file__).resolve().parents[2]))
TDIR = PROJ / "tables"

SHEETS = [
    ("Table 1 Baseline", "Table1_Baseline_Characteristics.csv"),
    ("Table 2 Primary HipFx", "Table2_Primary_HipFracture_Cox_FineGray.csv"),
    ("Table 3 Cum & Secondary", "Table3_Cumulative_Exposure_and_Secondary_Outcomes.csv"),
    ("Table 4 Subgroups", "Table_Subgroup_Analyses.csv"),
    ("Table S1a Crosswalk", "TableS1a_Variable_Crosswalk.csv"),
    ("Table S1b Inc vs Exc", "TableS1b_Included_vs_Excluded.csv"),
    ("Table S1c Riley EPV", "TableS1c_Riley_EPV_Check.csv"),
    ("Table S2 Sensitivity", "TableS2_Sensitivity_Analyses.csv"),
    ("Table S3 Exploratory", "TableS3_Exploratory_Subgroups_NonCausal.csv"),
    ("Table S4 Pred IECV ML", "TableS4_Prediction_IECV_and_ML.csv"),
    ("Table S4b Delta CIs", "TableS4b_Model_Delta_Uncertainty.csv"),
]

def main():
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    thick = Side(border_style="medium", color="1A202C")
    thin = Side(border_style="thin", color="4A5568")
    header_fill = PatternFill("solid", fgColor="EDF2F7")
    header_font = Font(name="Arial", size=10, bold=True, color="1A202C")
    body_font = Font(name="Arial", size=9.5, color="1A202C")

    for sheet_name, fname in SHEETS:
        fpath = TDIR / fname
        if not fpath.exists():
            print(f"  [WARN] Missing {fname}, skipping.")
            continue
        df = pd.read_csv(fpath)
        ws = wb.create_sheet(title=sheet_name[:31])
        # Header row
        for c_idx, col_name in enumerate(df.columns, start=1):
            cell = ws.cell(row=1, column=c_idx, value=str(col_name))
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = Border(top=thick, bottom=thin)
        # Data rows
        n_rows = len(df)
        for r_idx, row in enumerate(df.itertuples(index=False), start=2):
            is_last = (r_idx == n_rows + 1)
            for c_idx, val in enumerate(row, start=1):
                v_out = "" if pd.isna(val) else val
                cell = ws.cell(row=r_idx, column=c_idx, value=v_out)
                cell.font = body_font
                cell.alignment = Alignment(horizontal=("left" if c_idx <= 2 else "center"), vertical="center", wrap_text=True)
                if is_last:
                    cell.border = Border(bottom=thick)
        # Auto-fit column widths
        for col in ws.columns:
            max_len = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 46)
        ws.freeze_panes = "A2"

    out_xlsx = TDIR / "ALL_MANUSCRIPT_TABLES_CHARLS_2011_2023.xlsx"
    wb.save(out_xlsx)
    print(f"=== Saved Formatted Three-Line Excel Workbook: {out_xlsx} ===")

    # Verify all figures exist
    figs = sorted((PROJ / "figures").glob("*.*"))
    print(f"=== Generated Figures ({len(figs)} files) ===")
    for f in figs:
        print(f"  {f.name:52s} ({f.stat().st_size/1024:.1f} KB)")

if __name__ == "__main__":
    main()
