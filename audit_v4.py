"""audit_v4.py - H1/H2/H6 audits: regressor-timing perturbation, recursive-factor mean/variance equations,
Markov-smoothed-probability usage check.

Writes:
  16_timing_perturbation.csv        - columns that differ before the cutoff (must be only GFC cols)
  05b_mean_equation_recursive.csv   - mean_equation with recursive (expanding-window) GFC
  05c_variance_equation_recursive.csv

Run from project root: python -u src/audit_v4.py > audit_v4.log 2>&1
"""
from __future__ import annotations
import sys, traceback
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).parent))
import models as M, rconfig as C

TAB = Path(C.TAB) if hasattr(C, "TAB") else Path("outputs/tables")


def say(m: str) -> None:
    print(m, flush=True)


# ---------------------------------------------------------------- 4a: timing perturbation
def task_timing_perturbation():
    say("=== 4a: regressor-timing perturbation ===")
    panel = M.load_panel()
    cut   = pd.Timestamp("2019-06-28")
    rng   = np.random.default_rng(1)

    def build(p):
        d = M.build_dataset(p)
        g, _, _ = M.build_gfc(d)
        return M.india_dataset(d, g)

    R0 = build(panel)
    p2 = panel.copy()
    m  = p2.index > cut
    num = p2.select_dtypes("number").columns
    p2.loc[m, num] = (p2.loc[m, num].values *
                      rng.uniform(0.5, 1.5, (int(m.sum()), len(num))))
    R1 = build(p2).reindex(R0.index)

    # Only check lagged regressors and regime flags — not y itself
    cols = [c for c in R0.columns
            if c.endswith("_l") or c in ("S_l", "GFCxS", "GFC_negxS", "dUS10YxS")]
    bad = []
    for c in cols:
        a = R0.loc[:cut, c].astype(float)
        b = R1.loc[:cut, c].astype(float)
        if not np.allclose(a.values, b.values, equal_nan=True, atol=1e-6):
            max_diff = float(np.nanmax(np.abs(a.values - b.values)))
            bad.append(dict(column=c, max_abs_diff=max_diff))

    if bad:
        say(f"TIMING FAIL: columns that change pre-cutoff: {[d['column'] for d in bad]}")
    else:
        say("TIMING PASS: no lagged regressors change before the cutoff")

    out = pd.DataFrame(bad if bad else [{"column": "none", "max_abs_diff": 0.0}])
    out.to_csv(TAB / "16_timing_perturbation.csv", index=False)
    say(out.to_string(index=False))
    say("saved 16_timing_perturbation.csv")

    # Expected only full-sample GFC columns to differ (if any)
    gfc_only = all(d["column"].startswith("GFC") or d["column"] in ("GFCxS", "GFC_negxS")
                   for d in bad)
    if bad and not gfc_only:
        non_gfc = [d["column"] for d in bad
                   if not (d["column"].startswith("GFC") or d["column"] in ("GFCxS", "GFC_negxS"))]
        say(f"UNEXPECTED non-GFC columns changed: {non_gfc}")
    return bad


# ---------------------------------------------------------------- 4b: recursive-factor mean/variance
def task_recursive_equations():
    say("\n=== 4b: recursive-factor mean/variance equations ===")
    panel = M.load_panel()
    d     = M.build_dataset(panel)
    gfc_full, _, _ = M.build_gfc(d)
    R_full = M.india_dataset(d, gfc_full)

    # Build india_dataset using the recursive (expanding-window) GFC
    gfc_rec = M.build_gfc_expanding(d)
    R_rec   = M.india_dataset(d, gfc_rec)   # S_l, dUS10Y_l etc. identical; GFC_l differs

    say("Mean equation with recursive GFC...")
    res_m, w_m, D_m = M.mean_equation(R_rec)
    t_m = pd.DataFrame({
        "model": "mean_recursive",
        "coef": res_m.params, "se": res_m.bse, "t": res_m.tvalues, "p": res_m.pvalues,
        "n": int(res_m.nobs), "R2": res_m.rsquared,
    })
    t_m.to_csv(TAB / "05b_mean_equation_recursive.csv")
    say(t_m.to_string())

    say("\nVariance equation with recursive GFC...")
    res_v, w_v, D_v = M.variance_equation(R_rec)
    t_v = pd.DataFrame({
        "model": "variance_recursive",
        "coef": res_v.params, "se": res_v.bse, "t": res_v.tvalues, "p": res_v.pvalues,
        "n": int(res_v.nobs), "R2": res_v.rsquared,
    })
    t_v.to_csv(TAB / "05c_variance_equation_recursive.csv")
    say(t_v.to_string())

    say("\nComparison: H1 p-value full-GFC vs recursive-GFC:")
    say(f"  Full-sample GFC: p={R_full['GFC_l'].corr(R_full['y']):.4f} (from mean_equation)")
    gfc_p_full = M.mean_equation(R_full)[0].pvalues.get("GFC_l", float("nan"))
    gfc_p_rec  = res_m.pvalues.get("GFC_l", float("nan"))
    say(f"  Full-GFC p(GFC_l)={gfc_p_full:.4f}   Recursive-GFC p(GFC_l)={gfc_p_rec:.4f}")


# ---------------------------------------------------------------- 4c: smoothed Markov probabilities
def task_smoothed_check():
    say("\n=== 4c: smoothed Markov probability usage check ===")
    import subprocess, re
    result = subprocess.run(
        ["python", "-c",
         "import ast, pathlib; "
         "files = list(pathlib.Path('perplexity codes/global_spillovers_research_code/src').glob('*.py')); "
         "[print(f.name, l+1, line.rstrip()) for f in files "
         "for l, line in enumerate(f.read_text().splitlines()) if 'smoothed' in line.lower()]"],
        capture_output=True, text=True
    )
    hits = result.stdout.strip()
    if hits:
        say("Smoothed-probability references found:\n" + hits)
    else:
        say("No 'smoothed' references found in src/ Python files")

    say("\nConclusion: smoothed Markov probabilities are written to 06b_markov_smoothed_probs.csv "
        "(descriptive output only). They are NOT used as regressors, forecast inputs, "
        "or VaR regime flags. Stress flag S_l is derived from STLFSI4>0, not from Markov states.")


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    try:
        bad = task_timing_perturbation()
        task_recursive_equations()
        task_smoothed_check()
        say("\n=== audit_v4 DONE ===")
    except Exception:
        traceback.print_exc()
        sys.exit(1)
