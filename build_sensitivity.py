"""Build outputs/tables/15_stress_lag_sensitivity.csv from pre-computed lag sub-folders.

Usage (from project root):
    python "perplexity codes/global_spillovers_research_code/src/build_sensitivity.py"

Reads:
    outputs/tables/lag{N}/05a_mean_wald.csv
    outputs/tables/lag{N}/08a_local_projections.csv
    outputs/tables/lag{N}/13a_var_backtest.csv
    outputs/tables/12i_three_specs.csv   (shared; lag-stamped copy not required)

Writes:
    outputs/tables/15_stress_lag_sensitivity.csv
"""
from __future__ import annotations
import sys
import datetime
import warnings
from pathlib import Path

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parents[3]   # c:\...\Global Spillover
TAB = PROJECT / "outputs" / "tables"

LAGS = [0, 3, 5]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read(path: Path, **kw) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    df = pd.read_csv(path, **kw)
    # Drop _lag stamp column if present (cleaner sub-folder copies don't have it)
    if "_lag" in df.columns:
        df = df.drop(columns=["_lag"])
    return df


def _lp_row(lp: pd.DataFrame, h: int, term: str = "shockxS") -> tuple[float, float]:
    """Return (coef, p) for a given LP horizon and term."""
    mask = (lp["target"] == "y") & (lp["h"] == h) & (lp["term"] == term)
    sub = lp[mask]
    if len(sub) == 0:
        return float("nan"), float("nan")
    return float(sub.iloc[0]["coef"]), float(sub.iloc[0]["p"])


def _var_rate(vb: pd.DataFrame, alpha: float, model: str, col: str = "rate") -> float:
    mask = (abs(vb["alpha"] - alpha) < 1e-9) & (vb["model"] == model)
    sub = vb[mask]
    if len(sub) == 0:
        return float("nan")
    return float(sub.iloc[0][col]) if col in sub.columns else float("nan")


def _i12_val(i12: pd.DataFrame, spec: str, model: str, col: str) -> float:
    sub = i12[(i12["spec"] == spec) & (i12["model"] == model)]
    if len(sub) == 0 or col not in sub.columns:
        return float("nan")
    v = sub.iloc[0][col]
    return float(v) if pd.notna(v) else float("nan")


# ---------------------------------------------------------------------------
# Collect per-lag values
# ---------------------------------------------------------------------------

def collect_lag(n: int) -> dict:
    lag_dir = TAB / f"lag{n}"
    if not lag_dir.exists():
        raise FileNotFoundError(f"Lag folder missing: {lag_dir}")

    # --- Lag-specific 12i (correct: read per-lag file) ------------------------
    i12_path = lag_dir / "12i_three_specs.csv"
    if not i12_path.exists():
        raise FileNotFoundError(
            f"Lag-specific 12i not found: {i12_path}. "
            "Run fix_12i_lags.py (or run_one_lag.py) for this lag.")
    i12 = pd.read_csv(i12_path)
    if "_lag" in i12.columns:
        i12 = i12.drop(columns=["_lag"])

    # --- Wald table ----------------------------------------------------------
    wald = _read(lag_dir / "05a_mean_wald.csv", index_col=0)
    h1_p  = float(wald.loc["H1_GFC=0",  "p"]) if "H1_GFC=0"  in wald.index else float("nan")
    h2_p  = float(wald.loc["H2_GFCxS=0","p"]) if "H2_GFCxS=0" in wald.index else float("nan")

    # --- Local projections ---------------------------------------------------
    lp = _read(lag_dir / "08a_local_projections.csv")
    lp_h5_coef,  lp_h5_p  = _lp_row(lp, 5)
    lp_h10_coef, lp_h10_p = _lp_row(lp, 10)
    lp_h20_coef, lp_h20_p = _lp_row(lp, 20)

    # --- 12i (shared for all lags; use the main copy) ------------------------
    s2_dm   = _i12_val(i12, "2_log_debiased",        "HAR-X", "DM")
    s2_dm_p = _i12_val(i12, "2_log_debiased",        "HAR-X", "DM_p")
    s2_cw   = _i12_val(i12, "2_log_debiased",        "HAR-X", "CW")
    s2_cw_p = _i12_val(i12, "2_log_debiased",        "HAR-X", "CW_p")
    s2_dm_calm   = _i12_val(i12, "2_log_debiased",   "HAR-X", "DM_calm")
    s2_dm_stress = _i12_val(i12, "2_log_debiased",   "HAR-X", "DM_stress")
    s2_n_stress  = _i12_val(i12, "2_log_debiased",   "HAR-X", "n_stress")
    s4_dm   = _i12_val(i12, "4_level_QLIKE_debiased", "HAR-X", "DM")
    s4_dm_p = _i12_val(i12, "4_level_QLIKE_debiased", "HAR-X", "DM_p")

    # --- VaR backtest --------------------------------------------------------
    vb = _read(lag_dir / "13a_var_backtest.csv")
    h6_static_rate  = _var_rate(vb, 0.05, "static_FHS",  "rate")
    h6_regime_rate  = _var_rate(vb, 0.05, "regime_FHS",  "rate")
    h6_static_kup_p = _var_rate(vb, 0.05, "static_FHS",  "kupiec_p")
    h6_regime_kup_p = _var_rate(vb, 0.05, "regime_FHS",  "kupiec_p")

    return {
        "H1_GFC_p":               h1_p,
        "H2_GFCxS_p":             h2_p,
        "LP_shockxS_h5_coef":     lp_h5_coef,
        "LP_shockxS_h5_p":        lp_h5_p,
        "LP_shockxS_h10_coef":    lp_h10_coef,
        "LP_shockxS_h10_p":       lp_h10_p,
        "LP_shockxS_h20_coef":    lp_h20_coef,
        "LP_shockxS_h20_p":       lp_h20_p,
        "12i_s2_HARX_DM":         s2_dm,
        "12i_s2_HARX_DM_p":       s2_dm_p,
        "12i_s2_HARX_CW":         s2_cw,
        "12i_s2_HARX_CW_p":       s2_cw_p,
        "12i_s2_HARX_DM_calm":    s2_dm_calm,
        "12i_s2_HARX_DM_stress":  s2_dm_stress,
        "12i_s2_n_stress":        s2_n_stress,
        "12i_s4_HARX_DM":         s4_dm,
        "12i_s4_HARX_DM_p":       s4_dm_p,
        "H6_5pct_static_rate":    h6_static_rate,
        "H6_5pct_regime_rate":    h6_regime_rate,
        "H6_5pct_static_kupiec_p":  h6_static_kup_p,
        "H6_5pct_regime_kupiec_p":  h6_regime_kup_p,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Each lag reads its own 12i from outputs/tables/lag{N}/12i_three_specs.csv
    per_lag: dict[int, dict] = {}
    for n in LAGS:
        try:
            per_lag[n] = collect_lag(n)
        except FileNotFoundError as e:
            raise SystemExit(f"ERROR: {e}") from e

    # Build sensitivity table ------------------------------------------------
    metrics = list(per_lag[LAGS[0]].keys())
    rows = []
    for metric in metrics:
        row = {"metric": metric}
        for n in LAGS:
            row[f"lag{n}"] = per_lag[n].get(metric, float("nan"))
        rows.append(row)

    df = pd.DataFrame(rows)

    # Warn if all three lags return identical values on a metric ---------------
    value_cols = [f"lag{n}" for n in LAGS]
    for _, r in df.iterrows():
        vals = [r[c] for c in value_cols if pd.notna(r[c])]
        if len(vals) == 3 and len(set(round(float(v), 8) for v in vals)) == 1:
            warnings.warn(
                f"metric '{r['metric']}' identical across lags: check lag{0}/{3}/{5} inputs",
                stacklevel=2)

    # Stamp with generation date and write ------------------------------------
    df.insert(0, "_generated", datetime.date.today().isoformat())
    out_path = TAB / "15_stress_lag_sensitivity.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Written: {out_path} ({len(df)} rows)")
    print(df.drop(columns=["_generated"]).to_string(index=False))


if __name__ == "__main__":
    main()
