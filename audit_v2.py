"""audit_v2.py - units, DM/CW, causality, permutation, ablation, bootstrap CIs."""
from __future__ import annotations
import sys, traceback, argparse
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).parent))
import models as M, rconfig as C

TAB = Path(C.TAB) if hasattr(C, "TAB") else Path("outputs/tables")
SEED = getattr(C, "SEED", 42)
MIN_TRAIN = getattr(C, "MIN_TRAIN", 750)
REFIT = getattr(C, "REFIT_EVERY", 100)
FAILS: list[str] = []
def say(m): print(m, flush=True)

# ---------------------------------------------------------------- statistics
def _hac_t(d, lag=5):
    d = np.asarray(d, float); d = d[np.isfinite(d)]; T = len(d)
    if T < 20: return np.nan, np.nan
    m = d.mean(); u = d - m
    lrv = u @ u / T + 2 * sum((1 - j / (lag + 1)) * (u[j:] @ u[:-j]) / T for j in range(1, lag + 1))
    if not np.isfinite(lrv) or lrv <= 0: return np.nan, np.nan
    return m / np.sqrt(lrv / T) * np.sqrt((T - 1) / T), T

def dm(y, f0, f1, lag=5):
    """Negative => alternative (f1) better. Squared-error loss, same scale for all inputs."""
    t, T = _hac_t((y - f0) ** 2 - (y - f1) ** 2, lag)
    t = -t
    p = 2 * (1 - st.t.cdf(abs(t), T - 1)) if np.isfinite(t) else np.nan
    return float(t), float(p)

def cw(y, f0, f1, lag=5):
    """Positive => alternative better (nested pairs only)."""
    t, T = _hac_t((y - f0) ** 2 - ((y - f1) ** 2 - (f0 - f1) ** 2), lag)
    p = 1 - st.norm.cdf(t) if np.isfinite(t) else np.nan
    return float(t), float(p)

def qlike(f, v, eps=1e-12):
    r = (v + eps) / (f + eps); return float(np.mean(r - np.log(r) - 1))

def qlike_vec(f, v, eps=1e-12):
    r = (v + eps) / (f + eps); return r - np.log(r) - 1

def to_log(f, y):
    """Return forecasts on the log scale of y whether stored as logs or levels."""
    f = np.asarray(f, float)
    if np.all(f > 0) and abs(np.median(np.log(f)) - np.median(y)) < abs(np.median(f) - np.median(y)):
        return np.log(f)
    return f

# ---------------------------------------------------------------- data
def load_all(panel=None):
    panel = M.load_panel() if panel is None else panel
    d = M.build_dataset(panel); g, _, _ = M.build_gfc(d)
    return panel, d, M.india_dataset(d, g)

def features(d, R):
    """Pipeline-identical HAR and HAR-X feature frames (recursive GFC)."""
    v = R["lnV"].replace([np.inf, -np.inf], np.nan)
    F = pd.DataFrame({"d": v.shift(1), "w": v.rolling(5).mean().shift(1), "m": v.rolling(22).mean().shift(1)})
    X = F.copy()
    for c in ("dVIX_l", "dUS10Y_l", "S_l"):
        if c in R: X[c] = R[c]
    rec = M.build_gfc_expanding(d)
    lag = lambda s: s.reindex(d.index).ffill().shift(1)
    idx = R.index
    X["GFC_l"]     = lag(rec).reindex(idx)
    X["GFC_neg_l"] = lag(rec.clip(upper=0)).reindex(idx)
    X["GFC_pos_l"] = lag(rec.clip(lower=0)).reindex(idx)
    if "S_l" in R:
        X["GFC_negxS"] = X["GFC_neg_l"] * R["S_l"]
    return v, F, X

# ---------------------------------------------------------------- walk-forward
def walk_forward(y, X, kind, permute=False, seed=SEED, bias_corr=True):
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    rng = np.random.default_rng(seed)
    T = len(y); pred = np.full(T, np.nan)
    for t0 in range(MIN_TRAIN, T, REFIT):
        t1 = min(t0 + REFIT, T); Xtr, ytr = X.iloc[:t0], y.iloc[:t0].copy()
        if permute:                                    # block-shuffle the training target
            blocks = [ytr.values[i:i + 22] for i in range(0, len(ytr), 22)]
            rng.shuffle(blocks); ytr = pd.Series(np.concatenate(blocks), index=ytr.index)
        if kind == "OLS":
            m = sm.OLS(ytr, sm.add_constant(Xtr)).fit()
            pred[t0:t1] = m.predict(sm.add_constant(X.iloc[t0:t1], has_constant="add"))
            if bias_corr: pred[t0:t1] = pred[t0:t1] + 0.5 * m.scale
        else:
            mdl = (RandomForestRegressor(200, min_samples_leaf=20, n_jobs=1, random_state=seed) if kind == "RF"
                   else GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed))
            mdl.fit(Xtr, ytr)
            pred[t0:t1] = mdl.predict(X.iloc[t0:t1])
            if bias_corr: pred[t0:t1] = pred[t0:t1] + 0.5 * np.var(ytr - mdl.predict(Xtr))
    return pd.Series(pred, index=y.index)

# ---------------------------------------------------------------- tasks
def task_units_dm_cw():
    panel, d, R = load_all()
    P = pd.read_csv(TAB / "12d_forecasts.csv", index_col=0, parse_dates=True)
    P["y"] = R["lnV"].reindex(P.index)
    cols = [c for c in ["HAR", "HAR-X", "RF", "GBM", "GJR-GARCH"] if c in P]
    Pc = P[["y"] + cols].dropna(); y = Pc["y"].to_numpy(float)
    L = {c: to_log(Pc[c].to_numpy(float), y) for c in cols}
    gk = np.exp(y)
    say(f"window {Pc.index.min().date()} -> {Pc.index.max().date()} n={len(Pc)}")
    adj_line = float(np.mean((L["HAR"] - L["HAR-X"]) ** 2))
    gap_line = float(np.mean((y - L["HAR"]) ** 2) - np.mean((y - L["HAR-X"]) ** 2))
    say(f"mean adjustment: {adj_line:.6e} | MSE gap (HAR - HAR-X): {gap_line:.6e}")
    rows = []
    reg = R["S_l"].reindex(Pc.index).ffill().fillna(0).to_numpy(float) if "S_l" in R else np.zeros(len(Pc))
    for c in cols:
        r = dict(model=c, MSE_log=float(np.mean((y - L[c]) ** 2)), QLIKE_level=qlike(np.exp(L[c]), gk))
        if c != "HAR":
            r["DM"], r["DM_p"] = dm(y, L["HAR"], L[c])
            adj = float(np.mean((L["HAR"] - L[c]) ** 2)); gap = float(np.mean((y - L["HAR"]) ** 2) - np.mean((y - L[c]) ** 2))
            r["CW_adj"], r["MSE_gap"] = adj, gap
            if c == "HAR-X": r["CW"], r["CW_p"] = cw(y, L["HAR"], L[c])
            for lab, m in (("stress", reg == 1), ("calm", reg == 0)):
                if m.sum() >= 100: r[f"DM_{lab}"], r[f"DM_{lab}_p"] = dm(y[m], L["HAR"][m], L[c][m])
        rows.append(r)
    out = pd.DataFrame(rows)
    # ---- level-scale reconciliation + QLIKE-loss DM + regime counts ----
    gk_lvl = np.exp(y); f0_lvl = np.exp(L["HAR"])
    recon = []
    for c in cols:
        if c == "HAR":
            continue
        f1_lvl = np.exp(L[c])
        dm_lvl, _ = dm(gk_lvl, f0_lvl, f1_lvl)
        dq = qlike_vec(f0_lvl, gk_lvl) - qlike_vec(f1_lvl, gk_lvl)   # positive => alt better
        t_q, _T = _hac_t(dq)
        recon.append(dict(model=c, DM_MSE_level=dm_lvl, DM_QLIKE_loss=float(t_q)))
    if recon:
        out = out.merge(pd.DataFrame(recon), on="model", how="left")
    say(f"n_stress={int((reg == 1).sum())}  n_calm={int((reg == 0).sum())}")
    say("level-scale reconciliation:\n" + pd.DataFrame(recon).to_string(index=False))
    out.to_csv(TAB / "12f_dm_cw_audit.csv", index=False); say(out.to_string(index=False))
    saved = TAB / "12e_dm_cw_combined.csv"
    if saved.exists():
        s = pd.read_csv(saved).set_index("model")
        oi = out.set_index("model")
        for c in cols:
            if c in s.index and c != "HAR" and "DM_stat" in s:
                diff = abs(float(oi.loc[c, "DM"]) - float(s.loc[c, "DM_stat"]))
                say(f"DM check {c}: independent vs saved |diff|={diff:.4f}")
                if diff > 0.05: FAILS.append(f"DM mismatch {c}")

def task_causality(cutoff="2019-06-28"):
    panel = M.load_panel()
    def run(pn):
        d_ = M.build_dataset(pn); g_, _, _ = M.build_gfc(d_)
        return M.forecast_horse_race(M.india_dataset(d_, g_), d_)[3]
    P0 = run(panel); p2 = panel.copy(); rng = np.random.default_rng(1)
    cols = [c for c in p2.columns if c.endswith(("_close", "_open", "_high", "_low"))] + [c for c in ("US10Y", "VIX", "STLFSI4", "USDINR") if c in p2]
    m = p2.index > pd.Timestamp(cutoff)
    p2.loc[m, cols] = p2.loc[m, cols].values * rng.uniform(0.5, 1.5, (int(m.sum()), len(cols)))
    P1 = run(p2).reindex(P0.index)
    a, b = P0.loc[:cutoff], P1.loc[:cutoff]
    bad = ~np.isclose(a.values.astype(float), b.values.astype(float), atol=1e-9, equal_nan=True)
    if bad.any():
        FAILS.append(f"causality: future data changes past forecasts in {list(a.columns[bad.any(0)])}")
    say("causality test " + ("FAIL" if bad.any() else "PASS"))

def task_probe_ablation():
    panel, d, R = load_all(); v, F, X = features(d, R)
    ok = pd.concat([v, X], axis=1).dropna().index; y = v.loc[ok]
    sets = {"HAR_lags": F.loc[ok],
            "HAR+macro": X.loc[ok].drop(columns=["GFC_l", "GFC_neg_l", "GFC_pos_l", "GFC_negxS"]),
            "HAR+macro+recGFC": X.loc[ok]}
    base = walk_forward(y, F.loc[ok], "OLS"); rows = []
    for nm, Z in sets.items():
        for kind in ("OLS", "RF", "GBM"):
            for perm in (False, True):
                if nm == "HAR_lags" and kind == "OLS":
                    continue                      # base against itself
                f = walk_forward(y, Z, kind, permute=perm); msk = f.notna() & base.notna()
                t, p = dm(y[msk].values, base[msk].values, f[msk].values)
                rows.append(dict(features=nm, model=("OLS(HAR-X)" if kind == "OLS" else kind),
                                 permuted_target=perm, n=int(msk.sum()), DM=t, DM_p=p))
    out = pd.DataFrame(rows); out.to_csv(TAB / "12g_probe_ablation.csv", index=False); say(out.to_string(index=False))
    bad = out[(out.permuted_target) & (out.DM < -1.96)]
    if len(bad): FAILS.append("permuted-target ML still beats HAR: " + bad[["features", "model"]].to_string(index=False))

def task_reconcile():
    """Forecast-agreement diagnostics and bias-correction-off comparisons."""
    panel, d, R = load_all(); v, F, X = features(d, R)
    ok = pd.concat([v, X], axis=1).dropna().index; y = v.loc[ok]
    P = pd.read_csv(TAB / "12d_forecasts.csv", index_col=0, parse_dates=True)
    specs = (("OLS", "HAR", F.loc[ok]), ("OLS", "HAR-X", X.loc[ok]),
             ("RF", "RF", X.loc[ok]), ("GBM", "GBM", X.loc[ok]))
    say("--- agreement of audit forecasts with saved 12d (log scale, bias_corr=True) ---")
    agree = []
    for kind, col, Z in specs:
        f = walk_forward(y, Z, kind, bias_corr=True)
        pl = np.log(P[col].reindex(f.index).replace(0, np.nan))
        j = pd.concat([f, pl], axis=1).dropna()
        diff = j.iloc[:, 0] - j.iloc[:, 1]
        agree.append(dict(model=col, corr=float(j.corr().iloc[0, 1]),
                          mean_diff=float(diff.mean()), sd_diff=float(diff.std()), n=int(len(j))))
        say(f"{col}: corr={agree[-1]['corr']:.4f} mean_diff={agree[-1]['mean_diff']:.3f} sd_diff={agree[-1]['sd_diff']:.3f} n={len(j)}")
    say("--- bias_corr=False rerun: log-scale DM vs HAR ---")
    nb = {}
    for kind, col, Z in specs:
        nb[col] = walk_forward(y, Z, kind, bias_corr=False)
    rows = []
    for col in ("HAR-X", "RF", "GBM"):
        msk = nb["HAR"].notna() & nb[col].notna()
        t, p = dm(y[msk].values, nb["HAR"][msk].values, nb[col][msk].values)
        rows.append(dict(model=col, DM_nobias=t, DM_nobias_p=p, n=int(msk.sum())))
    say(pd.DataFrame(rows).to_string(index=False))
    say("--- QLIKE on levels (bias-corrected audit forecasts) ---")
    gk = np.exp(y)
    qrows = []
    for col in ("HAR", "HAR-X", "RF", "GBM"):
        fc = np.exp(nb[col]).reindex(y.index)
        m = np.isfinite(fc.to_numpy(float)) & np.isfinite(gk.to_numpy(float))
        qrows.append(dict(model=col,
                          QLIKE=qlike(fc.to_numpy(float)[m], gk.to_numpy(float)[m]),
                          n=int(m.sum())))
    say(pd.DataFrame(qrows).to_string(index=False))
    outc = pd.concat([pd.DataFrame(agree).add_prefix("agree_"),
                      pd.DataFrame(rows).add_prefix("dm_"),
                      pd.DataFrame(qrows).add_prefix("q_")], axis=1)
    outc.to_csv(TAB / "12h_reconcile.csv", index=False)
    say("saved 12h_reconcile.csv")

def task_bootstrap(B=200, block=20):
    panel, d, R = load_all(); X = M.connect_data(d)
    k = f"{C.INDIA}_ret"; rng = np.random.default_rng(SEED); n = len(X); vals = []
    for _ in range(B):
        starts = rng.integers(0, n - block, int(np.ceil(n / block)))
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        Xb = X.iloc[idx].reset_index(drop=True); Xb.index = X.index
        try:
            tab, tsi, _ = M.connectedness(Xb); vals.append((tsi, float(tab.loc[k, "net"])))
        except Exception: continue
    a = np.array(vals); tab0, tsi0, _ = M.connectedness(X)
    out = pd.DataFrame([dict(stat="TSI", point=tsi0, lo=np.percentile(a[:, 0], 2.5), hi=np.percentile(a[:, 0], 97.5), B=len(a)),
                        dict(stat="India_net", point=float(tab0.loc[k, "net"]), lo=np.percentile(a[:, 1], 2.5), hi=np.percentile(a[:, 1], 97.5), B=len(a))])
    out.to_csv(TAB / "09g_connectedness_bootstrap_ci.csv", index=False); say(out.to_string(index=False))

# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default="units,causality,probe,bootstrap")
    todo = ap.parse_args().only.split(",")
    for name, fn in (("units", task_units_dm_cw), ("causality", task_causality),
                     ("probe", task_probe_ablation), ("reconcile", task_reconcile),
                     ("bootstrap", task_bootstrap)):
        if name in todo:
            say(f"=== task {name} start ===")
            try: fn()
            except Exception: traceback.print_exc(); FAILS.append(f"{name} crashed")
    say("FAILURES: " + ("; ".join(FAILS) if FAILS else "none"))
    sys.exit(1 if FAILS else 0)
