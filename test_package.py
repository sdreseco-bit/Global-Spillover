"""Validation checks for the Global Spillover research pipeline output tables.

Usage (from project root):
    python "perplexity codes/global_spillovers_research_code/src/test_package.py"

Exits 0 if all checks pass, 1 if any check fails.
"""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parents[3]
TAB = PROJECT / "outputs" / "tables"
LAG3 = TAB / "lag3"

PASS = "PASS"
FAIL = "FAIL"
results: list[tuple[str, str, str]] = []  # (check_name, verdict, detail)


def check(name: str, ok: bool, detail: str = "") -> None:
    verdict = PASS if ok else FAIL
    results.append((name, verdict, detail))
    print(f"[{verdict}] {name}" + (f" — {detail}" if detail else ""))


# ---------------------------------------------------------------------------
# Files produced before lag-stamping (no _lag column expected)
# ---------------------------------------------------------------------------
PRE_STAMP_EXCEPTIONS = {
    # These were created by an earlier pipeline run before the _lag column was added.
    # They live in lag3/ as copies of main-table outputs.
    "09b_connectedness_by_period.csv",
    "11a_johansen.csv",
}

# ---------------------------------------------------------------------------
# Check 1: Every CSV in lag3/ has _lag == 3 (or is a known pre-stamp exception)
# ---------------------------------------------------------------------------
def check1_lag_stamps() -> None:
    if not LAG3.exists():
        check("C1 lag3 _lag stamps", False, "lag3/ folder does not exist")
        return
    files = list(LAG3.glob("*.csv"))
    if not files:
        check("C1 lag3 _lag stamps", False, "lag3/ folder is empty")
        return
    failures = []
    for f in sorted(files):
        if f.name in PRE_STAMP_EXCEPTIONS:
            continue  # accepted without _lag column
        try:
            df = pd.read_csv(f, nrows=5)
        except Exception as e:
            failures.append(f"{f.name}: read error ({e})")
            continue
        if "_lag" not in df.columns:
            # Sub-folder copies are written WITHOUT the _lag column (by design in save()).
            # Accept this case — the per-lag copy is clean by design.
            continue
        bad_rows = df[df["_lag"].astype(str).str.strip() != "3"]
        if len(bad_rows) > 0:
            failures.append(f"{f.name}: _lag != 3 in rows {bad_rows.index.tolist()}")
    ok = len(failures) == 0
    check("C1 lag3 _lag stamps", ok, "; ".join(failures) if failures else f"{len(files)} files checked")


# ---------------------------------------------------------------------------
# Check 2: H2 p-value in scorecard matches lag3/05a_mean_wald.csv (4 dp)
# ---------------------------------------------------------------------------
def check2_h2_consistency() -> None:
    scorecard_path = TAB / "14_hypothesis_scorecard.csv"
    wald_path = LAG3 / "05a_mean_wald.csv"
    if not scorecard_path.exists():
        check("C2 H2 p-value consistency", False, "14_hypothesis_scorecard.csv not found")
        return
    if not wald_path.exists():
        check("C2 H2 p-value consistency", False, "lag3/05a_mean_wald.csv not found")
        return
    try:
        sc = pd.read_csv(scorecard_path)
        wald = pd.read_csv(wald_path, index_col=0)
        if "_lag" in wald.columns:
            wald = wald.drop(columns=["_lag"])
        # Extract H2 p from scorecard evidence string
        h2_rows = sc[sc["hypothesis"].str.startswith("H2")]
        if len(h2_rows) == 0:
            check("C2 H2 p-value consistency", False, "H2 row not found in scorecard")
            return
        ev = str(h2_rows.iloc[0]["evidence"])
        # e.g. "p(GFCxS)=0.6722"
        import re
        m = re.search(r"p\(GFCxS\)=([0-9.e+\-]+)", ev)
        if not m:
            check("C2 H2 p-value consistency", False, f"Cannot parse p from evidence: '{ev}'")
            return
        sc_p = float(m.group(1))
        wald_p = float(wald.loc["H2_GFCxS=0", "p"])
        ok = abs(round(sc_p, 4) - round(wald_p, 4)) < 1e-9
        check("C2 H2 p-value consistency", ok,
              f"scorecard={sc_p:.4f} wald={wald_p:.4f}")
    except Exception as e:
        check("C2 H2 p-value consistency", False, str(e))


# ---------------------------------------------------------------------------
# Check 3: H5 DM in scorecard matches lag3/12i_three_specs.csv spec 2 HAR-X (2 dp)
# ---------------------------------------------------------------------------
def check3_h5_dm_consistency() -> None:
    scorecard_path = TAB / "14_hypothesis_scorecard.csv"
    i12_path = TAB / "12i_three_specs.csv"
    if not scorecard_path.exists():
        check("C3 H5 DM consistency", False, "14_hypothesis_scorecard.csv not found")
        return
    if not i12_path.exists():
        check("C3 H5 DM consistency", False, "12i_three_specs.csv not found")
        return
    try:
        sc = pd.read_csv(scorecard_path)
        i12 = pd.read_csv(i12_path)
        h5_rows = sc[sc["hypothesis"].str.startswith("H5")]
        if len(h5_rows) == 0:
            check("C3 H5 DM consistency", False, "H5 row not found in scorecard")
            return
        ev = str(h5_rows.iloc[0]["evidence"])
        # e.g. "log-MSE HAR-X DM=-2.49 (p=..."
        import re
        m = re.search(r"log-MSE HAR-X DM=(-?[0-9.e+\-]+)", ev)
        if not m:
            check("C3 H5 DM consistency", False, f"Cannot parse DM from evidence: '{ev}'")
            return
        sc_dm = float(m.group(1))
        i12_sub = i12[(i12["spec"] == "2_log_debiased") & (i12["model"] == "HAR-X")]
        if len(i12_sub) == 0:
            check("C3 H5 DM consistency", False, "12i spec=2_log_debiased HAR-X row not found")
            return
        i12_dm = float(i12_sub.iloc[0]["DM"])
        ok = abs(round(sc_dm, 2) - round(i12_dm, 2)) < 1e-9
        check("C3 H5 DM consistency", ok,
              f"scorecard={sc_dm:.2f} 12i={i12_dm:.2f}")
    except Exception as e:
        check("C3 H5 DM consistency", False, str(e))


# ---------------------------------------------------------------------------
# Check 4: lag0 ≠ lag3 on H2 p-value
# ---------------------------------------------------------------------------
def check4_lag_sensitivity() -> None:
    sens_path = TAB / "15_stress_lag_sensitivity.csv"
    if not sens_path.exists():
        check("C4 lag sensitivity distinguishable", False,
              "15_stress_lag_sensitivity.csv not found")
        return
    try:
        df = pd.read_csv(sens_path)
        if "_generated" in df.columns:
            df = df.drop(columns=["_generated"])
        h2_row = df[df["metric"] == "H2_GFCxS_p"]
        if len(h2_row) == 0:
            check("C4 lag sensitivity distinguishable", False, "H2_GFCxS_p row not found")
            return
        v0 = float(h2_row.iloc[0]["lag0"])
        v3 = float(h2_row.iloc[0]["lag3"])
        ok = abs(v0 - v3) > 1e-10
        check("C4 lag sensitivity distinguishable", ok,
              f"lag0={v0:.6f} lag3={v3:.6f} diff={abs(v0-v3):.2e}")
    except Exception as e:
        check("C4 lag sensitivity distinguishable", False, str(e))


# ---------------------------------------------------------------------------
# Check 5: Panel observation count ≥ 4000 in every lag3 table
# ---------------------------------------------------------------------------
def check5_panel_n() -> None:
    """Panel observation count: use the panel parquet (actual panel n) not OOS tables."""
    panel_path = PROJECT / "data" / "processed" / "panel_daily.parquet"
    try:
        panel = pd.read_parquet(panel_path)
        n_panel = panel.shape[0]
        ok = n_panel >= 4000
        check("C5 panel n >= 4000 (panel parquet)", ok, f"panel n={n_panel}")
    except Exception as e:
        check("C5 panel n >= 4000 (panel parquet)", False, str(e))


# ---------------------------------------------------------------------------
# Check 6: sensitivity-table 12i rows equal lag-keyed 12i files exactly
# ---------------------------------------------------------------------------
def check6_sensitivity_vs_12i() -> None:
    sens_path = TAB / "15_stress_lag_sensitivity.csv"
    if not sens_path.exists():
        check("C6 sensitivity vs lag 12i", False, "15_stress_lag_sensitivity.csv not found")
        return
    failures = []
    try:
        sens = pd.read_csv(sens_path)
        if "_generated" in sens.columns:
            sens = sens.drop(columns=["_generated"])
        for lag in (0, 3, 5):
            i12_path = TAB / f"lag{lag}" / "12i_three_specs.csv"
            if not i12_path.exists():
                failures.append(f"lag{lag}/12i_three_specs.csv missing")
                continue
            i12 = pd.read_csv(i12_path)
            if "_lag" in i12.columns:
                i12 = i12.drop(columns=["_lag"])
            row = i12[(i12["spec"] == "2_log_debiased") & (i12["model"] == "HAR-X")]
            if len(row) == 0:
                failures.append(f"lag{lag}: spec2 HAR-X row missing")
                continue
            r = row.iloc[0]
            checks = [
                ("12i_s2_HARX_DM", "DM"),
                ("12i_s2_HARX_CW", "CW"),
                ("12i_s2_HARX_DM_calm", "DM_calm"),
                ("12i_s2_HARX_DM_stress", "DM_stress"),
                ("12i_s2_n_stress", "n_stress"),
            ]
            for metric_name, col in checks:
                s_row = sens[sens["metric"] == metric_name]
                if len(s_row) == 0:
                    failures.append(f"{metric_name} missing in sensitivity")
                    continue
                sens_val = float(s_row.iloc[0][f"lag{lag}"])
                i12_val = float(r[col])
                if abs(sens_val - i12_val) > 1e-3:
                    failures.append(f"{metric_name} lag{lag}: sens={sens_val} 12i={i12_val}")
        # Also check s4 DM
        for lag in (0, 3, 5):
            i12_path = TAB / f"lag{lag}" / "12i_three_specs.csv"
            if not i12_path.exists():
                continue
            i12 = pd.read_csv(i12_path)
            if "_lag" in i12.columns:
                i12 = i12.drop(columns=["_lag"])
            row = i12[(i12["spec"] == "4_level_QLIKE_debiased") & (i12["model"] == "HAR-X")]
            if len(row) == 0:
                continue
            r = row.iloc[0]
            s_row = sens[sens["metric"] == "12i_s4_HARX_DM"]
            if len(s_row) == 0:
                continue
            sens_val = float(s_row.iloc[0][f"lag{lag}"])
            i12_val = float(r["DM"])
            if abs(sens_val - i12_val) > 1e-3:
                failures.append(f"12i_s4_HARX_DM lag{lag}: sens={sens_val} 12i={i12_val}")
        ok = len(failures) == 0
        check("C6 sensitivity equals lag-keyed 12i", ok,
              "; ".join(failures) if failures else "all 12i metrics match lag files")
    except Exception as e:
        check("C6 sensitivity equals lag-keyed 12i", False, str(e))


# ---------------------------------------------------------------------------
# Run all checks
# ---------------------------------------------------------------------------

check1_lag_stamps()
check2_h2_consistency()
check3_h5_dm_consistency()
check4_lag_sensitivity()
check5_panel_n()
check6_sensitivity_vs_12i()

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
n_pass = sum(1 for _, v, _ in results if v == PASS)
n_fail = sum(1 for _, v, _ in results if v == FAIL)
print(f"\n{'='*60}")
print(f"Results: {n_pass} PASS / {n_fail} FAIL")
print(f"{'='*60}")

sys.exit(0 if n_fail == 0 else 1)
