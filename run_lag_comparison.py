"""
run_lag_comparison.py
Runs audit_v3 --refresh at STRESS_LAG = 0, 3, 5 in sequence.
Saves:
  outputs/tables/12i_lag{n}.csv    for each lag
  outputs/tables/12j_lag{n}.csv    for each lag
  outputs/tables/sl_diff.csv       share of days S_l differs between lag-0 and lag-5
  outputs/tables/13_vbt_lags.csv   var_backtest violation rates at each lag

All three lags use a fresh walk_forward (no cache on entry; cache is rebuilt per lag and
then deleted before the next lag).
"""
from __future__ import annotations
import os, sys, shutil, traceback
from pathlib import Path
import numpy as np, pandas as pd

PROJECT = Path(__file__).resolve().parents[2]      # …/Global Spillover
sys.path.insert(0, str(Path(__file__).parent))

TAB = Path("outputs/tables")
CACHE = TAB / "_cache_NB.parquet"

def say(m): print(m, flush=True)


def build_sl(lag: int):
    """Return the full-length S_l series for a given STRESS_LAG."""
    os.environ["STRESS_LAG"] = str(lag)
    # Force rconfig and models to reload with new env value
    import importlib
    import rconfig as C
    import models as M
    importlib.reload(C)
    importlib.reload(M)
    panel = M.load_panel()
    d     = M.build_dataset(panel)
    gfc, _, _ = M.build_gfc(d)
    R = M.india_dataset(d, gfc)
    return R["S_l"].copy() if "S_l" in R.columns else pd.Series(dtype=float)


def run_audit_v3_at_lag(lag: int):
    """Delete cache, set STRESS_LAG, run audit_v3 --refresh, save 12i/12j copies."""
    # Delete existing cache so walk_forward rebuilds from scratch
    if CACHE.exists():
        CACHE.unlink()
        say(f"  deleted cache")

    os.environ["STRESS_LAG"] = str(lag)

    # Force module reload so STRESS_LAG takes effect inside audit_v3 imports
    import importlib, rconfig, models, audit_v2, audit_v3
    importlib.reload(rconfig)
    importlib.reload(models)
    importlib.reload(audit_v2)
    importlib.reload(audit_v3)

    say(f"\n{'='*60}")
    say(f"=== STRESS_LAG={lag} ===")
    say(f"{'='*60}")
    audit_v3.run(refresh=True)

    # Copy outputs
    for src, dst in ((TAB / "12i_three_specs.csv",   TAB / f"12i_lag{lag}.csv"),
                     (TAB / "12j_harx_ablation.csv",  TAB / f"12j_lag{lag}.csv"),
                     (TAB / "12h_reconcile.csv",       TAB / f"12h_lag{lag}.csv")):
        if src.exists():
            shutil.copy2(src, dst)
            say(f"  saved {dst.name}")

    # Clean cache for next lag
    if CACHE.exists():
        CACHE.unlink()
        say(f"  deleted cache after lag={lag}")


def check_sl_diff():
    """Compare S_l between lag=0 and lag=5; save share-different table."""
    say("\n=== S_l difference: lag0 vs lag5 ===")
    s0 = build_sl(0)
    s5 = build_sl(5)
    common = s0.index.intersection(s5.index)
    a = s0.loc[common].astype(float)
    b = s5.loc[common].astype(float)
    diff = (a != b) | (a.isna() & ~b.isna()) | (~a.isna() & b.isna())
    n_diff = int(diff.sum()); n_total = len(common)
    say(f"  common obs={n_total}, days where S_l differs={n_diff} ({100*n_diff/n_total:.2f}%)")
    say(f"  lag0 stress_days={int((a==1).sum())}  lag5 stress_days={int((b==1).sum())}")
    result = pd.DataFrame([{
        "n_common": n_total, "n_diff": n_diff,
        "share_diff": round(n_diff / n_total, 4),
        "lag0_stress_days": int((a == 1).sum()),
        "lag5_stress_days": int((b == 1).sum()),
    }])
    result.to_csv(TAB / "sl_diff.csv", index=False)
    say(result.to_string(index=False))
    return n_diff


def collect_vbt():
    """Read the lag-5 var_backtest from the lag5 folder."""
    rows = []
    for lag in (0, 5):
        src = Path(f"outputs/tables_stresslag{lag}/13a_var_backtest.csv")
        if src.exists():
            df = pd.read_csv(src)
            df["lag"] = lag
            rows.append(df)
        else:
            say(f"  {src} not found — was step 13 run at lag={lag}?")
    if rows:
        out = pd.concat(rows, ignore_index=True)
        out.to_csv(TAB / "13_vbt_lags.csv", index=False)
        say("\n=== var_backtest by lag ===")
        say(out[["lag", "alpha", "model", "n", "violations", "rate"]].to_string(index=False))
    return rows


def compare_12i():
    """Print the key DM / CW rows side-by-side across lags."""
    say("\n=== 12i spec-2 HAR-X comparison across lags ===")
    for lag in (0, 3, 5):
        f = TAB / f"12i_lag{lag}.csv"
        if not f.exists():
            say(f"  lag{lag}: file not found")
            continue
        df = pd.read_csv(f)
        s2 = df[(df.spec == "2_log_debiased") & (df.model == "HAR-X")]
        if len(s2):
            r = s2.iloc[0]
            say(f"  lag{lag}: DM={r['DM']:.4f} p={r['DM_p']:.4f}  CW={r['CW']:.4f} p={r['CW_p']:.2e}"
                f"  DM_calm={r.get('DM_calm', float('nan')):.4f}"
                f"  DM_stress={r.get('DM_stress', float('nan')):.4f} p_stress={r.get('DM_stress_p', float('nan')):.4f}")


if __name__ == "__main__":
    try:
        # S_l difference check first (fast)
        n_diff = check_sl_diff()
        say(f"\nS_l differs on {n_diff} days between lag0 and lag5.")

        # var_backtest from saved folders
        collect_vbt()

        # Fresh audit_v3 runs at lag 0, 3, 5
        for lag in (0, 3, 5):
            run_audit_v3_at_lag(lag)

        compare_12i()
        say("\n=== run_lag_comparison DONE ===")
    except Exception:
        traceback.print_exc()
        sys.exit(1)
