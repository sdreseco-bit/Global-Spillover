"""make_stress_sensitivity.py - compare lag0 vs lag5 pipeline results."""
from pathlib import Path
import pandas as pd, numpy as np

HERE = Path(".")

def _read(folder, fname, **kw):
    p = HERE / folder / fname
    return pd.read_csv(p, **kw) if p.exists() else None

rows = {}

for lag, folder in ((0, "outputs/tables_stresslag0"), (5, "outputs/tables_stresslag5")):
    if not Path(folder).exists():
        rows.setdefault("NOTE", {})[f"lag{lag}"] = f"folder {folder} not found"
        continue

    # H2 Wald p
    wald = _read(folder, "05a_mean_wald.csv", index_col=0)
    if wald is not None and "H2_GFCxS=0" in wald.index:
        rows.setdefault("H2_GFCxS_p", {})[f"lag{lag}"] = round(float(wald.loc["H2_GFCxS=0", "p"]), 6)

    # H1 Wald p
    if wald is not None and "H1_GFC=0" in wald.index:
        rows.setdefault("H1_GFC_p", {})[f"lag{lag}"] = round(float(wald.loc["H1_GFC=0", "p"]), 8)

    # LP shockxS coefs and p at h=5,10,20
    lp = _read(folder, "08a_local_projections.csv")
    if lp is not None:
        for h in (5, 10, 20):
            sub = lp[(lp.target == "y") & (lp.term == "shockxS") & (lp.h == h)]
            if len(sub):
                rows.setdefault(f"LP_shockxS_h{h}_coef", {})[f"lag{lag}"] = round(float(sub.iloc[0]["coef"]), 4)
                rows.setdefault(f"LP_shockxS_h{h}_p",    {})[f"lag{lag}"] = round(float(sub.iloc[0]["p"]), 4)

    # 12i HAR-X spec 2 and spec 4
    i12 = _read(folder, "12i_three_specs.csv")
    if i12 is not None:
        for sp_key, sp_name in (("s2", "2_log_debiased"), ("s4", "4_level_QLIKE_debiased")):
            sub = i12[(i12.spec == sp_name) & (i12.model == "HAR-X")]
            if len(sub):
                r = sub.iloc[0]
                rows.setdefault(f"12i_{sp_key}_HARX_DM",    {})[f"lag{lag}"] = round(float(r["DM"]), 4)
                rows.setdefault(f"12i_{sp_key}_HARX_DM_p",  {})[f"lag{lag}"] = round(float(r["DM_p"]), 4)
                if sp_key == "s2":
                    rows.setdefault("12i_s2_HARX_DM_calm",   {})[f"lag{lag}"] = round(float(r.get("DM_calm",   np.nan)), 4)
                    rows.setdefault("12i_s2_HARX_DM_stress", {})[f"lag{lag}"] = round(float(r.get("DM_stress", np.nan)), 4)
                    rows.setdefault("12i_s2_HARX_CW",         {})[f"lag{lag}"] = round(float(r.get("CW",        np.nan)), 4)
                    rows.setdefault("12i_s2_HARX_CW_p",       {})[f"lag{lag}"] = round(float(r.get("CW_p",      np.nan)), 6)

    # H6 violation rates
    vb = _read(folder, "13a_var_backtest.csv")
    if vb is not None:
        for a_level in (0.01, 0.05):
            for model in ("static_FHS", "regime_FHS"):
                sub = vb[(abs(vb.alpha - a_level) < 1e-6) & (vb.model == model)]
                if len(sub):
                    rows.setdefault(f"H6_alpha{a_level}_{model}_rate", {})[f"lag{lag}"] = round(float(sub.iloc[0]["rate"]), 5)

out = pd.DataFrame(rows).T.reset_index()
out.columns = ["metric", "lag0", "lag5"]
out.to_csv("outputs/tables/15_stress_lag_sensitivity.csv", index=False)
print(out.to_string(index=False))
print("saved 15_stress_lag_sensitivity.csv")
