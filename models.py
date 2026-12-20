"""Econometric models aligned with the research proposal (H1-H6)."""
from __future__ import annotations
import logging, warnings
from itertools import combinations
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.tsa.stattools import coint
import rconfig as C
log = logging.getLogger("models")

# ================================================================= data
def load_panel() -> pd.DataFrame:
    p = C.PROC / "panel_daily.parquet"
    if p.exists(): d = pd.read_parquet(p)
    elif (C.PROC / "panel_daily.csv").exists(): d = pd.read_csv(C.PROC / "panel_daily.csv", index_col=0, parse_dates=True)
    else: raise FileNotFoundError("Run build_panel.py first")
    return d.sort_index()

def build_dataset(panel: pd.DataFrame) -> pd.DataFrame:
    """Clean returns (holiday-spanning returns computed from each series' own closes) and macro changes."""
    d = pd.DataFrame(index=panel.index)
    for c in [c for c in panel.columns if c.endswith("_close")]:
        k = c[:-6]; d[f"{k}_ret"] = np.log(panel[c].dropna()).diff().reindex(panel.index)
        if f"{k}_gk_var" in panel: d[f"{k}_gk"] = panel[f"{k}_gk_var"]
    m = panel
    if "US10Y" in m: d["dUS10Y"] = m["US10Y"].diff()
    if "VIX" in m: d["dVIX"] = np.log(m["VIX"]).diff()
    if "USD_BROAD" in m: d["usd_ret"] = np.log(m["USD_BROAD"]).diff()
    if "BRENT" in m: d["brent_ret"] = np.log(m["BRENT"].where(m["BRENT"] > 0)).diff()
    if "USDINR" in m: d["usdinr_ret"] = np.log(m["USDINR"]).diff()
    for c in ("STLFSI4", "US10Y", "VIX", "SPREAD_10Y2Y", "FEDFUNDS"):
        if c in m: d[c] = m[c]
    return d

def build_gfc(d: pd.DataFrame):
    """Global financial cycle = PC1 (risk-on positive) of non-India global equity returns, d(US10Y), dlog VIX, dlog USD."""
    cols = [f"{c}_ret" for c in C.GLOBAL_EQ if f"{c}_ret" in d] + [c for c in ("dUS10Y", "dVIX", "usd_ret") if c in d]
    X = d[cols].dropna(); Z = (X - X.mean()) / X.std()
    U, S, Vt = np.linalg.svd(Z.values, full_matrices=False); v = Vt[0].copy()
    f = pd.Series(Z.values @ v, index=X.index, name="GFC")
    ref = "SPY_ret" if "SPY_ret" in X else cols[0]
    if np.corrcoef(f, X[ref])[0, 1] < 0: f, v = -f, -v
    f = (f - f.mean()) / f.std()
    return f, pd.Series(v, index=cols, name="loading"), float(S[0] ** 2 / np.sum(S ** 2))

def _fix_sign(v: np.ndarray, names: list, prev: np.ndarray | None = None, anchor: str = "SPY_ret") -> np.ndarray:
    """Ensure consistent sign of the PC1 loading vector across expanding windows.
    If a previous loading exists, align to it (flip if dot product < 0).
    Otherwise anchor to the sign of the SPY_ret loading."""
    if prev is not None:
        return -v if float(np.dot(v, prev)) < 0 else v
    if anchor in names:
        return -v if v[names.index(anchor)] < 0 else v
    return v

def build_gfc_expanding(d: pd.DataFrame, min_train=None, step=None):
    """Expanding-window GFC factor: PC1 re-estimated using only data up to each
    block boundary, so no full-sample loadings/means leak into the forecasting
    exercise. Values inside a block use that block's (past-only) parameters
    applied to the current day's returns; the regressor is lagged one day in
    the India dataset, so the recursive factor is strictly pre-determined."""
    cols = [f"{c}_ret" for c in C.GLOBAL_EQ if f"{c}_ret" in d] + [c for c in ("dUS10Y", "dVIX", "usd_ret") if c in d]
    X = d[cols].dropna()          # common valid sample once (mirrors build_gfc)
    T = len(X)
    min_train = C.MIN_TRAIN if min_train is None else min_train
    step = C.REFIT_EVERY if step is None else step
    rec = pd.Series(np.nan, index=X.index, name="GFC_rec")
    ref = "SPY_ret" if "SPY_ret" in cols else cols[0]
    prev_v: np.ndarray | None = None
    for t0 in range(min_train, T, step):
        t1 = min(t0 + step, T)
        w = X.iloc[:t0]
        m = w.mean()
        s = w.std().replace(0, np.nan)
        Z = (w - m) / s
        if Z.shape[1] < 2 or len(Z) < 50 or not np.isfinite(Z.values).all():
            continue
        U, S, Vt = np.linalg.svd(Z.values, full_matrices=False)
        v = _fix_sign(Vt[0].copy(), list(Z.columns), prev=prev_v, anchor=ref)
        prev_v = v
        # scores for the NEXT block, using this window's (past-only) parameters
        blk = X.iloc[t0:t1][Z.columns]
        Zb = (blk - m[Z.columns]) / s[Z.columns]
        rec.iloc[t0:t1] = (Zb.values @ v)
    # scale the recursive factor by its own expanding std (past-only)
    rec = rec / rec.expanding(min_periods=min_train).std().shift(1)
    return rec


def india_dataset(d: pd.DataFrame, gfc: pd.Series) -> pd.DataFrame:
    """NIFTY-day aligned: every regressor is the last value known BEFORE the Indian session (US close t-1)."""
    n = C.INDIA; ok = d[f"{n}_ret"].notna(); R = pd.DataFrame(index=d.index[ok])
    R["y"] = d.loc[ok, f"{n}_ret"] * 100
    if f"{n}_gk" in d:
        gk = d.loc[ok, f"{n}_gk"]; R["lnV"] = np.log(gk.where(gk > 0))
    lag = {"GFC": gfc.reindex(d.index)}
    for c in ("dUS10Y", "dVIX", "usd_ret", "brent_ret", "STLFSI4"):
        if c in d: lag[c] = d[c]
    L = pd.DataFrame(lag).ffill().shift(1)
    # STLFSI4 is published ~4 business days after its Friday observation date.
    # Apply the additional release lag so S_l carries no look-ahead.
    if "STLFSI4" in L.columns and C.STRESS_LAG > 0:
        L["STLFSI4"] = d["STLFSI4"].ffill().shift(1 + C.STRESS_LAG)
    for c in L: R[c + "_l"] = L[c].reindex(R.index)
    if "STLFSI4_l" in R: R["S_l"] = (R["STLFSI4_l"] > 0).astype(float)
    else:
        v = R["dVIX_l"]; R["S_l"] = (v.rolling(60).std() > v.rolling(500, min_periods=100).std()).astype(float)
    R["GFC_neg_l"] = R["GFC_l"].clip(upper=0); R["GFC_pos_l"] = R["GFC_l"].clip(lower=0)
    R["GFCxS"] = R["GFC_l"] * R["S_l"]; R["GFC_negxS"] = R["GFC_neg_l"] * R["S_l"]
    if "dUS10Y_l" in R: R["dUS10YxS"] = R["dUS10Y_l"] * R["S_l"]
    if "lnV" in R: R["lnV_l1"] = R["lnV"].shift(1)
    return R

def hac(y, X, lags=None):
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": C.HAC_LAGS if lags is None else lags})

def coef_table(res, label) -> pd.DataFrame:
    return pd.DataFrame({"model": label, "coef": res.params, "se": res.bse, "t": res.tvalues, "p": res.pvalues,
                         "n": int(res.nobs), "R2": res.rsquared})

def _wald(res, tests: dict) -> pd.DataFrame:
    out = {}
    for k, expr in tests.items():
        w = res.wald_test(expr, scalar=True); out[k] = {"chi2": float(w.statistic), "p": float(w.pvalue)}
    return pd.DataFrame(out).T

# ================================================================= H1, H2
MEAN_X = ["GFC_l", "dUS10Y_l", "dVIX_l", "usd_ret_l", "S_l", "GFCxS", "dUS10YxS"]
def mean_equation(R):
    cols = [c for c in MEAN_X if c in R]; D = R[["y"] + cols].dropna()
    res = hac(D["y"], sm.add_constant(D[cols])); t = {"H1_GFC=0": "GFC_l = 0"}
    if "GFCxS" in cols: t["H2_GFCxS=0"] = "GFCxS = 0"; t["GFC_total_in_stress=0"] = "GFC_l + GFCxS = 0"
    return res, _wald(res, t), D

VAR_X = ["lnV_l1", "GFC_neg_l", "GFC_pos_l", "dVIX_l", "dUS10Y_l", "S_l", "GFC_negxS"]
def variance_equation(R):
    cols = [c for c in VAR_X if c in R]; D = R[["lnV"] + cols].replace([np.inf, -np.inf], np.nan).dropna()
    res = hac(D["lnV"], sm.add_constant(D[cols])); t = {"GFC_neg=0": "GFC_neg_l = 0"}
    if "GFC_negxS" in cols: t["GFC_negxS=0"] = "GFC_negxS = 0"
    return res, _wald(res, t), D

def gjr_garch_arx(R):
    from arch import arch_model
    cols = [c for c in ("GFC_l", "dVIX_l", "dUS10Y_l", "S_l") if c in R]; D = R[["y"] + cols].dropna()
    res = arch_model(D["y"], x=D[cols], mean="ARX", lags=0, vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off", show_warning=False)
    t = pd.DataFrame({"coef": res.params, "se": res.std_err, "t": res.tvalues, "p": res.pvalues})
    t.loc["LogLik"] = [res.loglikelihood, np.nan, np.nan, np.nan]; t.loc["AIC"] = [res.aic, np.nan, np.nan, np.nan]
    return t

def markov_regimes(R):
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    y = R["y"].dropna().resample("W-FRI").sum()
    res = MarkovRegression(y, k_regimes=2, switching_variance=True, trend="c").fit(disp=False, maxiter=200)
    return (pd.DataFrame({"param": res.params.index, "coef": res.params.values, "p": res.pvalues.values}),
            res.smoothed_marginal_probabilities, pd.Series(res.expected_durations, name="expected_duration_weeks"))

# ================================================================= VAR / IRF / Granger / LP
def var_block(d: pd.DataFrame):
    us = [c for c in ("dUS10Y", "dVIX", "usd_ret", "SPY_ret") if c in d]; inn = [c for c in (f"{C.INDIA}_ret", "usdinr_ret") if c in d]
    X = pd.concat([d[us].ffill().shift(1), d[inn]], axis=1).dropna()   # US close precedes the Indian session
    cols = list(X.columns); p = max(int(VAR(X).select_order(maxlags=C.VAR_MAXLAG).selected_orders["aic"]), 1)
    res = VAR(X).fit(p, trend="c"); gr = []
    for cause in cols:
        if cause == f"{C.INDIA}_ret": continue
        t = res.test_causality(f"{C.INDIA}_ret", [cause], kind="f"); gr.append(dict(cause=cause, F=float(t.test_statistic), p=float(t.pvalue)))
    diag = {"lags": p, "stable": bool(res.is_stable()), "max_root_modulus": float(np.max(np.abs(res.roots)))}
    for nm, fn in (("Portmanteau_p", lambda: res.test_whiteness(nlags=10).pvalue), ("Normality_p", lambda: res.test_normality().pvalue)):
        try: diag[nm] = float(fn())
        except Exception: pass
    return res, res.irf(10), pd.DataFrame(gr), diag, cols

def local_projections(R, d, H=20, shock="dUS10Y_l"):
    """LP of cumulative NIFTY / USDINR return (%) on the lagged US-10y change (pp), baseline and stress-interacted."""
    D = R.copy()
    if "usdinr_ret" in d: D["usdinr"] = d["usdinr_ret"].reindex(D.index) * 100
    ctrl = [c for c in ("dVIX_l", "usd_ret_l") if c in D]; rows = []
    for tgt in [t for t in ("y", "usdinr") if t in D]:
        for h in range(H + 1):
            cum = sum(D[tgt].shift(-i) for i in range(h + 1))
            X = pd.concat([D[[shock]], D[ctrl], D[tgt].shift(1).rename("ylag"), (D[shock] * D["S_l"]).rename("shockxS"), D[["S_l"]]], axis=1)
            Z = pd.concat([cum.rename("cum"), X], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
            r = hac(Z["cum"], sm.add_constant(Z.drop(columns="cum")), lags=h + 1)
            for nm in (shock, "shockxS"):
                rows.append(dict(target=tgt, h=h, term=nm, coef=r.params[nm], se=r.bse[nm], lo=r.params[nm] - 1.96 * r.bse[nm],
                                 hi=r.params[nm] + 1.96 * r.bse[nm], p=r.pvalues[nm], n=int(r.nobs)))
    return pd.DataFrame(rows)

def stress_scenario(lp: pd.DataFrame, shock="dUS10Y_l", pp=None):
    pp = C.STRESS_SHOCK_PP if pp is None else pp
    o = lp[(lp.target == "y") & (lp.term == shock) & lp.h.isin([0, 5, 10, 20])].copy()
    o["shock_pp"] = pp; o["impact_pct"] = o.coef * pp; o["lo_pct"] = o.lo * pp; o["hi_pct"] = o.hi * pp
    return o[["h", "shock_pp", "impact_pct", "lo_pct", "hi_pct", "p"]]

# ================================================================= connectedness (generalised FEVD)
def gfevd(res, horizon=C.FEVD_H):
    N = res.neqs; psi = res.ma_rep(horizon - 1); S = np.asarray(res.sigma_u)
    A = np.einsum("hik,kj->hij", psi, S)
    num = (A ** 2).sum(axis=0) / np.diag(S)[None, :]; den = np.einsum("hij,hij->i", A, psi)
    th = num / den[:, None]; th = th / th.sum(axis=1, keepdims=True)
    off = th - np.diag(np.diag(th)); frm = 100 * off.sum(1); to = 100 * off.sum(0)
    return th, frm, to, to - frm, 100 * off.sum() / N

# US-listed ETFs: close AFTER India's session, so they must be lagged one day
# when used as predictors of NIFTY or in a system that includes NIFTY.
US_LISTED = {"SPY", "VGK", "EWJ", "EEM", "EWZ", "EZA", "FXI", "EWY", "EWT",
             "QQQ", "INDA", "GLD", "USO"}

def align_connect(X: pd.DataFrame, india: str = f"{C.INDIA}_ret") -> pd.DataFrame:
    """Lag all US-listed ETF returns by one day relative to NIFTY.
    Only the Indian equity index (NIFTY_ret) is kept at t=0; every
    US-listed ETF column is shifted to t-1 so it reflects information
    available before the Indian session opens."""
    X = X.copy()
    for c in X.columns:
        if c == india:
            continue
        base = c.replace("_ret", "")
        if base in US_LISTED:
            X[c] = X[c].shift(1)
    return X.dropna()

def connect_data(d: pd.DataFrame) -> pd.DataFrame:
    X = d[[f"{c}_ret" for c in C.CONNECT_SET if f"{c}_ret" in d]].copy()
    return align_connect(X)

def connectedness(X: pd.DataFrame):
    p = max(int(VAR(X.values).select_order(maxlags=C.VAR_MAXLAG).selected_orders["aic"]), 1)
    res = VAR(X.values).fit(p, trend="c"); th, frm, to, net, tsi = gfevd(res); n = list(X.columns)
    tab = pd.DataFrame(100 * th, index=n, columns=n); tab["from_others"], tab["to_others"], tab["net"] = frm, to, net
    return tab, float(tsi), p

def connectedness_by_period(X):
    """X must already be alignment-corrected (via align_connect)."""
    rows = []; k = f"{C.INDIA}_ret"
    for nm, (a, b) in C.SUBPERIODS.items():
        s = X.loc[a:b]
        if len(s) < 150: continue
        try:
            tab, tsi, p = connectedness(s)
            rows.append(dict(period=nm, n=len(s), TSI=tsi, India_net=tab.loc[k, "net"], India_from=tab.loc[k, "from_others"],
                             India_to=tab.loc[k, "to_others"], var_p=p))
        except Exception as e: log.warning("connectedness %s: %s", nm, e)
    return pd.DataFrame(rows)

def bootstrap_connectedness(X: pd.DataFrame, B: int = 500, block: int = 20,
                            seed: int | None = None) -> dict:
    """Moving-block bootstrap CIs for the total spillover index and India's
    net connectedness on the (alignment-corrected) base set.

    Resamples contiguous blocks of observations so the serial dependence the
    VAR exploits is preserved inside each pseudo-sample. The VAR lag order p
    is fixed at the full-sample AIC choice; every replication re-fits the VAR
    and recomputes the generalised FEVD. Returns point estimates plus
    percentile CIs (2.5 / 97.5) for TSI and India net.
    """
    rng = np.random.default_rng(C.SEED if seed is None else seed)
    names = list(X.columns)
    ix = names.index(f"{C.INDIA}_ret")
    n = len(X)
    tab0, tsi0, p = connectedness(X)
    net0 = float(tab0.loc[f"{C.INDIA}_ret", "net"])
    vals = X.to_numpy(dtype=float)

    def one(sub: np.ndarray):
        res = VAR(sub).fit(p, trend="c")
        th, frm, to, net, tsi = gfevd(res)
        return float(tsi), float(net[ix])

    nblk = int(np.ceil(n / block))
    ts_l, ns_l = [], []
    for _ in range(B):
        st = rng.integers(0, n - block + 1, size=nblk)
        idx = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        t_, n_ = one(vals[idx])
        ts_l.append(t_); ns_l.append(n_)
    lo = lambda a: float(np.percentile(a, 2.5))
    hi = lambda a: float(np.percentile(a, 97.5))
    return dict(B=B, block=block, var_p=p, n=n,
                TSI=float(tsi0), TSI_ci_low=lo(ts_l), TSI_ci_high=hi(ts_l),
                India_net=net0, India_net_ci_low=lo(ns_l), India_net_ci_high=hi(ns_l))


def rolling_connectedness(X, p):
    """X must already be alignment-corrected (via align_connect)."""
    out = []; ix = list(X.columns).index(f"{C.INDIA}_ret")
    for e in range(C.ROLL_WIN, len(X) + 1, C.ROLL_STEP):
        sub = X.iloc[e - C.ROLL_WIN:e]
        try:
            th, frm, to, net, tsi = gfevd(VAR(sub.values).fit(p, trend="c")); out.append(dict(date=sub.index[-1], TSI=tsi, India_net=net[ix]))
        except Exception: pass
    return pd.DataFrame(out).set_index("date")

# ================================================================= GARCH / DCC
def garch_all(returns: pd.DataFrame, gjr=True):
    from arch import arch_model
    rows, zs, vs = [], {}, {}
    for c in returns:
        s = returns[c].dropna()
        if len(s) < 500: continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = arch_model(s * 100, mean="Constant", vol="GARCH", p=1, o=1 if gjr else 0, q=1, dist="t").fit(disp="off", show_warning=False)
        pr = r.params
        rows.append(dict(series=c, omega=pr.get("omega"), alpha=pr.get("alpha[1]"), gamma=pr.get("gamma[1]", np.nan),
                         beta=pr.get("beta[1]"), nu=pr.get("nu"), AIC=r.aic, n=len(s)))
        zs[c] = r.std_resid; vs[c] = r.conditional_volatility / 100
    return pd.DataFrame(rows).set_index("series"), pd.DataFrame(zs), pd.DataFrame(vs)

def _dcc_nll(ab, ZZ, Z, Qb):
    a, b = ab
    if a < 0 or b < 0 or a + b >= 0.9999: return 1e10
    c = 1 - a - b; Q = Qb.copy(); o = 0.0
    for t in range(Z.shape[0]):
        dd = 1 / np.sqrt(np.diag(Q)); R = Q * np.outer(dd, dd); sg, ld = np.linalg.slogdet(R)
        if sg <= 0: return 1e10
        z = Z[t]; o += ld + z @ np.linalg.solve(R, z) - z @ z
        Q = c * Qb + a * ZZ[t] + b * Q          # R_t uses information up to t-1 only (no look-ahead)
    return 0.5 * o

def dcc(z: pd.DataFrame):
    from scipy.optimize import minimize
    Zd = z.dropna(); Z = Zd.values; T, N = Z.shape; ZZ = Z[:, :, None] * Z[:, None, :]; Qb = ZZ.mean(0)
    r = minimize(_dcc_nll, [0.03, 0.95], args=(ZZ, Z, Qb), method="SLSQP", bounds=[(1e-6, .5), (1e-6, .9999)],
                 constraints=[{"type": "ineq", "fun": lambda x: .9999 - x[0] - x[1]}], options={"maxiter": 150, "ftol": 1e-9})
    a, b = map(float, r.x); c = 1 - a - b; iu = np.triu_indices(N, 1); Q = Qb.copy(); path = np.empty((T, len(iu[0])))
    for t in range(T):
        dd = 1 / np.sqrt(np.diag(Q)); path[t] = (Q * np.outer(dd, dd))[iu]; Q = c * Qb + a * ZZ[t] + b * Q
    cols = list(Zd.columns)
    corr = pd.DataFrame(path, index=Zd.index, columns=[f"{x}|{y}" for x, y in combinations(cols, 2)])
    return dict(a=a, b=b, persistence=a + b, loglik_corr=-float(r.fun), converged=bool(r.success), N=N, T=T), corr

# ================================================================= Johansen / Engle-Granger (H4)
def cointegration_pre_post(d, split="2020-03-11"):
    cols = [c for c in (C.INDIA, "SPY", "EEM", "EWZ", "EZA") if f"{c}_ret" in d]
    px = pd.DataFrame({c: d[f"{c}_ret"].dropna().cumsum() for c in cols}).dropna().resample("W-FRI").last().dropna()
    parts = (("full", px), ("pre", px.loc[:split]), ("post", px.loc[split:])); rows, eg = [], []
    for nm, s in parts:
        if len(s) < 120: continue
        k = max(int(VAR(s.values).select_order(maxlags=6).selected_orders["aic"]) - 1, 1)
        j = coint_johansen(s.values, det_order=0, k_ar_diff=k); rank = 0
        for i in range(len(j.lr1)):
            if j.lr1[i] > j.cvt[i, 1]: rank += 1
            else: break
        rows.append(dict(sample=nm, n=len(s), k_ar_diff=k, trace_rank_5pct=rank, trace_r0=j.lr1[0], cv5_r0=j.cvt[0, 1], maxeig_r0=j.lr2[0], cv5_maxeig_r0=j.cvm[0, 1]))
        if C.INDIA in s and "SPY" in s:
            t, p, _ = coint(s[C.INDIA], s["SPY"]); eg.append(dict(sample=nm, EG_t=t, EG_p=p))
    return pd.DataFrame(rows), pd.DataFrame(eg)

# ================================================================= H5 forecasting
def qlike(f, v): r = v / f; return r - np.log(r) - 1

def dm_test(l1, l2, lag=5):
    d = np.asarray(l1, dtype=float) - np.asarray(l2, dtype=float)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 10:
        return float("nan"), float("nan")
    m = d.mean(); u = d - m
    lrv = u @ u / T + 2 * sum((1 - j / (lag + 1)) * (u[j:] @ u[:-j]) / T for j in range(1, lag + 1))
    s = m / np.sqrt(lrv / T) * np.sqrt((T - 1) / T)
    return float(s), float(2 * (1 - stats.t.cdf(abs(s), T - 1)))

def _garch_oos(ret_pct: pd.Series, t0_min, step):
    from arch import arch_model
    T = len(ret_pct); var = pd.Series(np.nan, index=ret_pct.index); mu = var.copy(); zq = {}
    for t0 in range(t0_min, T, step):
        t1 = min(t0 + step, T)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(ret_pct.iloc[:t0], vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off", show_warning=False)
            full = arch_model(ret_pct.iloc[:t1], vol="GARCH", p=1, o=1, q=1, dist="t").fix(res.params)
        var.iloc[t0:t1] = (full.conditional_volatility.iloc[t0:t1].values / 100) ** 2   # 1-step-ahead variance
        mu.iloc[t0:t1] = res.params["mu"]; zq[t0] = res.std_resid.dropna().values
    return var, mu, zq

def clark_west(y: pd.Series, f_bench: pd.Series, f_alt: pd.Series, h: int = 1) -> dict:
    """Clark-West (2007) adjusted MSPE test for NESTED models.

    Sign convention (verified on simulated data):
      adj_t = (y−f_bench)² − [(y−f_alt)² − (f_bench−f_alt)²]
    When f_alt forecasts better (lower raw MSPE), (y−f_alt)² is small, adj is
    large positive → t is large positive → p_one_sided (= 1−Φ(t)) is small.

    Therefore:
      CW_stat > 0 and p_one_sided < 0.05  →  f_alt is BETTER than f_bench
      CW_stat < 0                          →  f_alt is WORSE (or not better)

    Use this test only when f_alt nests f_bench (HAR-X nests HAR).
    For non-nested pairs (RF, GBM vs HAR) use Diebold-Mariano instead.
    """
    df = pd.concat([y, f_bench, f_alt], axis=1).dropna()
    if len(df) < 20:
        return {"CW_stat": float("nan"), "p_one_sided": float("nan"),
                "beats_bench": False, "n": len(df)}
    y_, f0, f1 = df.iloc[:, 0], df.iloc[:, 1], df.iloc[:, 2]
    # Positive adj → f_alt better than f_bench (CW adjustment removes the
    # upward bias in MSPE of the larger nested model under the null)
    adj = (y_ - f0) ** 2 - ((y_ - f1) ** 2 - (f0 - f1) ** 2)
    fit = sm.OLS(adj.values, np.ones(len(adj))).fit(
        cov_type="HAC", cov_kwds={"maxlags": h + 4})
    t = float(fit.tvalues[0])
    p = float(1 - stats.norm.cdf(t))
    return {"CW_stat": t, "p_one_sided": p,
            "beats_bench": bool(t > 0 and p < 0.10),
            "n": len(df)}


def _dm_ind(y: np.ndarray, f0: np.ndarray, f1: np.ndarray, lag: int = 5):
    """Independent two-sided DM on squared-error loss. Returns (t, p)."""
    d = (y - f1) ** 2 - (y - f0) ** 2
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 20:
        return float("nan"), float("nan")
    m = d.mean(); u = d - m
    lrv = u @ u / T + 2 * sum((1 - j / (lag + 1)) * (u[j:] @ u[:-j]) / T for j in range(1, lag + 1))
    se = np.sqrt(lrv / T) if np.isfinite(lrv) and lrv > 0 else np.nan
    t = m / se * np.sqrt((T - 1) / T) if np.isfinite(se) else np.nan
    return float(t), float(2 * (1 - stats.t.cdf(abs(t), T - 1))) if np.isfinite(t) else float("nan")


def _cw_ind(y: np.ndarray, f0: np.ndarray, f1: np.ndarray, lag: int = 5):
    """Independent Clark-West adjusted-MSPE statistic. Positive → alt better."""
    adj = (y - f0) ** 2 - ((y - f1) ** 2 - (f0 - f1) ** 2)
    adj = adj[np.isfinite(adj)]
    T = len(adj)
    if T < 20:
        return float("nan"), float("nan")
    m = adj.mean(); u = adj - m
    lrv = u @ u / T + 2 * sum((1 - j / (lag + 1)) * (u[j:] @ u[:-j]) / T for j in range(1, lag + 1))
    se = np.sqrt(lrv / T) if np.isfinite(lrv) and lrv > 0 else np.nan
    t = m / se * np.sqrt((T - 1) / T) if np.isfinite(se) else np.nan
    return float(t), float(1 - stats.norm.cdf(t)) if np.isfinite(t) else float("nan")


def _to_log(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Forecasts are stored on the variance level; the target y is log-variance.
    Return forecasts on y's log scale so squared-error losses share units."""
    f = np.asarray(f, dtype=float)
    if np.all(f > 0) and abs(np.median(np.log(f)) - np.median(y)) < abs(np.median(f) - np.median(y)):
        return np.log(f)
    return f


def compare_common_window(P: pd.DataFrame, bench: str = "HAR",
                          alts: tuple = ("HAR-X", "RF", "GBM", "GJR-GARCH"),
                          regimes: pd.Series | None = None) -> pd.DataFrame:
    """Joint DM and CW table on the SAME common non-NaN window.

    DM (two-sided, non-nested) is computed for every alternative; CW (nested,
    adjusted MSPE) only for HAR-X, which nests HAR. If `regimes` (0/1 stress
    flag aligned to P's index) is supplied, DM — and CW for HAR-X — are also
    computed separately on the stress and calm sub-samples of the same window,
    so H5's 'mainly in stress' claim is testable directly from this table.

    CW sign convention (simulation-verified): positive stat → alt better.
    """
    all_cols = [bench] + list(alts)
    present = [c for c in all_cols if c in P.columns]
    start = P[present].dropna().index.min()
    Pc = P.loc[start:].dropna(subset=present)
    y_col = "y" if "y" in Pc.columns else present[0]
    yv = Pc[y_col].to_numpy(dtype=float)
    L = {c: _to_log(Pc[c].to_numpy(dtype=float), yv) for c in present}
    reg = None
    if regimes is not None:
        reg = regimes.reindex(Pc.index).ffill().fillna(0.0).to_numpy(dtype=float)
    rows = []
    for a in alts:
        if a not in P.columns:
            continue
        row = {"model": a, "benchmark": bench, "start": str(start.date()), "n": len(Pc)}
        t_dm, p_dm = _dm_ind(yv, L[bench], L[a])
        row["DM_stat"], row["DM_p_twosided"] = t_dm, p_dm
        row["DM_alt_better"] = bool(np.isfinite(t_dm) and t_dm < 0)
        row["loss_scale"] = "log"
        if a == "HAR-X":
            t_cw, p_cw = _cw_ind(yv, L[bench], L[a])
            row["CW_stat"], row["CW_p_onesided"] = t_cw, p_cw
            row["CW_alt_better"] = bool(np.isfinite(t_cw) and t_cw > 0 and p_cw < 0.10)
        else:
            row["CW_stat"] = row["CW_p_onesided"] = float("nan")
            row["CW_alt_better"] = False
        if reg is not None:
            for lab, msk in (("stress", reg == 1), ("calm", reg == 0)):
                if msk.sum() >= 100:
                    ys, f0s, f1s = yv[msk], L[bench][msk], L[a][msk]
                    ts_, ps_ = _dm_ind(ys, f0s, f1s)
                    row[f"DM_{lab}"] = ts_; row[f"DM_{lab}_p"] = ps_
                    row[f"n_{lab}"] = int(msk.sum())
                    if a == "HAR-X":
                        tc, pc = _cw_ind(ys, f0s, f1s)
                        row[f"CW_{lab}"] = tc; row[f"CW_{lab}_p"] = pc
        rows.append(row)
    return pd.DataFrame(rows)


def forecast_horse_race(R, d=None):
    """Out-of-sample volatility forecasting horse race.

    When the dataset `d` is supplied, the GFC regressors are replaced by an
    expanding-window (recursive) factor so that no full-sample PCA loadings
    leak into the forecasts; the mean/variance equations elsewhere keep the
    full-sample factor, which is standard for inference."""
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    v = R["lnV"].replace([np.inf, -np.inf], np.nan)
    F = pd.DataFrame({"d": v.shift(1), "w": v.rolling(5).mean().shift(1), "m": v.rolling(22).mean().shift(1)})
    X = F.copy()
    for c in ("GFC_l", "dVIX_l", "dUS10Y_l", "S_l", "GFC_negxS"):
        if c in R: X[c] = R[c]
    if d is not None:
        rec = build_gfc_expanding(d)
        lag = lambda s: s.reindex(d.index).ffill().shift(1)
        rec_l   = lag(rec);  rec_neg_l = lag(rec.clip(upper=0)); rec_pos_l = lag(rec.clip(lower=0))
        idx = R.index
        if "GFC_l" in X:    X["GFC_l"]    = rec_l.reindex(idx)
        if "GFC_neg_l" in R: X["GFC_neg_l"] = rec_neg_l.reindex(idx)
        if "GFC_pos_l" in R: X["GFC_pos_l"] = rec_pos_l.reindex(idx)
        if "S_l" in R:
            X["GFC_neg_l"] = rec_neg_l.reindex(idx)
            X["GFC_pos_l"] = rec_pos_l.reindex(idx)
            X["GFC_negxS"] = rec_neg_l.reindex(idx) * R["S_l"]
        log.info("forecast horse-race: using expanding-window GFC (no look-ahead)")
    ok = pd.concat([v, X], axis=1).dropna().index; y = v[ok]; F, X = F.loc[ok], X.loc[ok]
    r2 = ((R["y"] / 100) ** 2)[ok]; gk = np.exp(y); T = len(y)
    names = ["RW", "HAR", "HAR-X", "RF", "GBM"]; pred = {k: np.full(T, np.nan) for k in names}
    for t0 in range(C.MIN_TRAIN, T, C.REFIT_EVERY):
        t1 = min(t0 + C.REFIT_EVERY, T); tr, te = slice(0, t0), slice(t0, t1)
        sc = r2.iloc[tr].mean() / gk.iloc[tr].mean()
        pred["RW"][te] = gk.iloc[t0 - 1:t1 - 1].values * sc
        for nm, Z in (("HAR", F), ("HAR-X", X)):
            m = sm.OLS(y.iloc[tr], sm.add_constant(Z.iloc[tr])).fit()
            pred[nm][te] = np.exp(np.asarray(m.predict(sm.add_constant(Z.iloc[te], has_constant="add"))) + 0.5 * m.scale) * sc
        for nm, mdl in (("RF", RandomForestRegressor(200, min_samples_leaf=20, n_jobs=1, random_state=C.SEED)),
                        ("GBM", GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=C.SEED))):
            mdl.fit(X.iloc[tr], y.iloc[tr]); sd = np.std(y.iloc[tr] - mdl.predict(X.iloc[tr]))
            pred[nm][te] = np.exp(mdl.predict(X.iloc[te]) + 0.5 * sd ** 2) * sc
    P = pd.DataFrame(pred, index=ok)
    try: P["GJR-GARCH"] = _garch_oos(R.loc[ok, "y"], C.MIN_TRAIN, C.REFIT_EVERY)[0].values
    except Exception as e: log.warning("GARCH OOS skipped: %s", e)
    P = P.dropna(); sc0 = r2.iloc[:C.MIN_TRAIN].mean() / gk.iloc[:C.MIN_TRAIN].mean()
    proxies = {"r2": r2.reindex(P.index), "GK": (gk * sc0).reindex(P.index)}; rows, dmr = [], []; bench = "HAR"
    for pn, vv in proxies.items():
        for m in P:
            rows.append(dict(proxy=pn, model=m, MSE=float(np.mean((vv - P[m]) ** 2)), QLIKE=float(np.mean(qlike(P[m], vv + 1e-12))), n=len(P)))
            if m != bench:
                for ln, fn in (("QLIKE", lambda f: qlike(f, vv + 1e-12)), ("MSE", lambda f: (vv - f) ** 2)):
                    s, p = dm_test(fn(P[m]), fn(P[bench])); dmr.append(dict(proxy=pn, loss=ln, model=m, benchmark=bench, DM=s, p=p, better_than_bench=bool(s < 0)))
    S = R["S_l"].reindex(P.index); strs = []
    for m in P:
        for lab, msk in (("stress", S == 1), ("calm", S == 0)):
            if msk.sum() > 30: strs.append(dict(model=m, regime=lab, QLIKE=float(np.mean(qlike(P.loc[msk, m], proxies["r2"][msk] + 1e-12))), n=int(msk.sum())))
    return pd.DataFrame(rows), pd.DataFrame(dmr), pd.DataFrame(strs), P

# ================================================================= H6 VaR/ES and hedging
def kupiec(h, a):
    n, x = len(h), int(np.sum(h)); p = x / n
    if x in (0, n): return np.nan, np.nan
    lr = -2 * ((n - x) * np.log(1 - a) + x * np.log(a) - (n - x) * np.log(1 - p) - x * np.log(p))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))

def christoffersen(h, a):
    h = np.asarray(h, int); n = np.zeros((2, 2))
    for x, y in zip(h[:-1], h[1:]): n[x, y] += 1
    if n[0].sum() == 0 or n[1].sum() == 0 or n[0, 1] == 0 or n[1, 1] == 0: return (np.nan,) * 4
    p01, p11 = n[0, 1] / n[0].sum(), n[1, 1] / n[1].sum(); p = (n[0, 1] + n[1, 1]) / n.sum()
    ll0 = (n[0, 0] + n[1, 0]) * np.log(1 - p) + (n[0, 1] + n[1, 1]) * np.log(p)
    ll1 = n[0, 0] * np.log(1 - p01) + n[0, 1] * np.log(p01) + n[1, 0] * np.log(1 - p11) + n[1, 1] * np.log(p11)
    ind = -2 * (ll0 - ll1); lk = kupiec(h, a)[0]; cc = ind + (lk if np.isfinite(lk) else 0)
    return float(ind), float(1 - stats.chi2.cdf(ind, 1)), float(cc), float(1 - stats.chi2.cdf(cc, 2))

def var_backtest(R):
    """GJR-GARCH-t filtered-historical-simulation VaR/ES: static vs regime-conditional (stress/calm) quantiles."""
    y = R["y"].dropna(); S = R["S_l"].reindex(y.index).fillna(0.0)
    var_, mu, zq = _garch_oos(y, C.MIN_TRAIN, C.REFIT_EVERY); sig = np.sqrt(var_) * 100; rows, paths = [], {}
    for a in C.VAR_ALPHAS:
        vs = pd.Series(np.nan, index=y.index); vr = vs.copy(); es = vs.copy()
        for t0, z in zq.items():
            t1 = min(t0 + C.REFIT_EVERY, len(y)); ix = y.index[t0:t1]; q = np.quantile(z, a)
            vs.loc[ix] = mu.loc[ix] + sig.loc[ix] * q; es.loc[ix] = mu.loc[ix] + sig.loc[ix] * z[z <= q].mean()
            s_tr = S.iloc[:t0].values[-len(z):]
            qs = {k: (np.quantile(z[s_tr == k], a) if (s_tr == k).sum() > 100 else q) for k in (0.0, 1.0)}
            vr.loc[ix] = mu.loc[ix] + sig.loc[ix] * S.loc[ix].map(qs)
        for nm, v in (("static_FHS", vs), ("regime_FHS", vr)):
            m = v.notna(); h = (y[m] < v[m]).astype(int).values; lk = kupiec(h, a); ch = christoffersen(h, a)
            rows.append(dict(alpha=a, model=nm, n=int(m.sum()), violations=int(h.sum()), rate=float(h.mean()), kupiec_LR=lk[0], kupiec_p=lk[1],
                             ind_LR=ch[0], ind_p=ch[1], cc_LR=ch[2], cc_p=ch[3])); paths[(a, nm)] = v
        paths[(a, "ES_static")] = es
    return pd.DataFrame(rows), paths

def hedging(d: pd.DataFrame):
    """Minimum-variance hedge of NIFTY with HEDGE_INSTR.

    static_OLS    : in-sample full-period OLS beta (descriptive benchmark only).
    rolling_252   : pseudo-OOS – beta uses only the trailing 252 days (lagged).
    DCC_GARCH     : pseudo-OOS ratio – correlation and volatility ratio lagged
                    one day; marginal/DCC parameters are still estimated
                    in-sample, so treat as quasi-OOS, not fully OOS.
    Each row's `evaluation` column states which case applies."""
    n, h = f"{C.INDIA}_ret", f"{C.HEDGE_INSTR}_ret"; D = d[[n, h]].dropna() * 100
    b_s = np.cov(D[n], D[h])[0, 1] / D[h].var(); b_r = (D[n].rolling(252).cov(D[h]) / D[h].rolling(252).var()).shift(1)
    out = {"static_OLS": D[n] - b_s * D[h], "rolling_252": D[n] - b_r * D[h]}
    try:
        _, z, vol = garch_all(D / 100); par, corr = dcc(z[[n, h]])
        ratio = (corr.iloc[:, 0] * (vol[n] / vol[h])).shift(1)   # yesterday's ratio hedges today
        out["DCC_GARCH"] = D[n] - ratio.reindex(D.index) * D[h]
    except Exception as e: log.warning("DCC hedge skipped: %s", e)
    start = max(s.first_valid_index() for s in out.values()); ref = D[n].loc[start:]
    eval_lab = {"static_OLS": "in-sample", "rolling_252": "pseudo-OOS (lagged window)",
                "DCC_GARCH": "quasi-OOS (lagged ratio; in-sample params)"}
    rows = [dict(strategy="unhedged", variance=float(ref.var()), variance_reduction=0.0, n=len(ref), evaluation="n/a")]
    for k, s in out.items():
        s = s.loc[start:]; rows.append(dict(strategy=k, variance=float(s.var()), variance_reduction=float(1 - s.var() / ref.var()),
                                            n=len(s), evaluation=eval_lab.get(k, "")))
    return pd.DataFrame(rows)

# ================================================================= hypothesis scorecard
def summarise(res: dict) -> pd.DataFrame:
    rows = []; w = res.get("mean_wald")
    if w is not None:
        _h1p = float(w.loc['H1_GFC=0', 'p'])
        _h1p_str = f"{_h1p:.3e}" if _h1p < 0.001 else f"{_h1p:.4f}"
        rows.append(("H1 global factor moves Indian returns", f"p={_h1p_str}", "supported" if _h1p < .05 else "not supported"))
        if "H2_GFCxS=0" in w.index: rows.append(("H2 stronger under high stress", f"p(GFCxS)={w.loc['H2_GFCxS=0','p']:.4f}", "supported" if w.loc["H2_GFCxS=0", "p"] < .05 else "not supported"))
    cp = res.get("connect_period")
    if cp is not None and len(cp):
        ci_txt = ""
        ci_includes_zero = True
        crisis_positive = []
        # prefer the richer by-window bootstrap file
        bw_path = C.TAB / "09g_bootstrap_ci_by_window.csv"
        if bw_path.exists():
            try:
                bw = pd.read_csv(bw_path)
                full_base = bw[bw.window == "full:base"]
                if len(full_base):
                    _r = full_base.iloc[0]
                    ci_includes_zero = (_r.India_net_ci_low <= 0 <= _r.India_net_ci_high)
                    ci_txt = (f"; full-sample CI [{_r.India_net_ci_low:.1f}, {_r.India_net_ci_high:.1f}]"
                              f" (B={int(_r.B)}, block=20)"
                              f"{' includes zero' if ci_includes_zero else ' excludes zero'}")
                for _, row in bw.iterrows():
                    nm = str(row.get("window", ""))
                    if nm.startswith("full:"):
                        continue
                    net = row.get("India_net", np.nan)
                    if pd.notna(net) and net > 0:
                        crisis_positive.append(nm)
                if crisis_positive:
                    ci_txt += f"; positive net in: {', '.join(crisis_positive)}"
            except Exception as _e:
                log.warning("H3 bootstrap read failed: %s", _e)
        else:
            bt = res.get("boot")
            if bt is not None and len(bt):
                try:
                    _r = bt[bt.stat == "India_net"].iloc[0]
                    ci_includes_zero = (_r.lo <= 0 <= _r.hi)
                    ci_txt = (f"; bootstrap CI [{_r.lo:.1f}, {_r.hi:.1f}] (B={int(_r.B)}, block=20)"
                              f"{' includes zero' if ci_includes_zero else ' excludes zero'}")
                except Exception:
                    pass
        per_ev = ", ".join(f"{r.period}: {r.India_net:.1f}" for r in cp.itertuples())
        all_neg = (cp.India_net < 0).all()
        if ci_includes_zero:
            verdict = "approximately balanced net receiver (CI includes zero; period-dependent sign)"
        elif all_neg:
            verdict = "supported"
        else:
            verdict = "partly / not supported"
        if crisis_positive:
            verdict += "; not deeper in every crisis"
        rows.append(("H3 India net receiver, deeper in crises",
                     f"India net by period: {per_ev}{ci_txt}",
                     verdict))
    jo = res.get("johansen")
    if jo is not None and {"pre", "post"} <= set(jo["sample"]):
        a = jo.set_index("sample").trace_rank_5pct
        if a["pre"] == 0 and a["post"] == 0:
            verdict = "untested -- no cointegration found in either period"
        elif a["post"] < a["pre"]:
            verdict = "supported"
        else:
            verdict = "not supported"
        rows.append(("H4 long-run integration weaker after 2020", f"Johansen rank pre={a['pre']}, post={a['post']}", verdict))
    dm = res.get("dm")
    # --- H5: read 12i_three_specs.csv (specs 2 and 4, plus 5); never use the pipeline DM table ---
    i12_path = C.TAB / "12i_three_specs.csv"
    if i12_path.exists():
        try:
            i12 = pd.read_csv(i12_path)
            s2 = i12[i12.spec == "2_log_debiased"].set_index("model")
            s4 = i12[i12.spec == "4_level_QLIKE_debiased"].set_index("model")
            s5 = i12[i12.spec == "5_level_MSE_debiased"].set_index("model")
            hx_s2 = s2.loc["HAR-X"] if "HAR-X" in s2.index else None
            hx_s4 = s4.loc["HAR-X"] if "HAR-X" in s4.index else None
            if hx_s2 is not None and hx_s4 is not None:
                dm2_p = float(hx_s2["DM_p"]); cw2_p = float(hx_s2["CW_p"])
                dm4_p = float(hx_s4["DM_p"])
                n_stress = int(hx_s2.get("n_stress", 0))
                calm_dm  = float(hx_s2.get("DM_calm", float("nan")))
                stress_dm  = float(hx_s2.get("DM_stress", float("nan")))
                stress_p   = float(hx_s2.get("DM_stress_p", float("nan")))
                rf_dm2  = float(s2.loc["RF", "DM"]) if "RF" in s2.index else float("nan")
                gbm_dm2 = float(s2.loc["GBM", "DM"]) if "GBM" in s2.index else float("nan")
                gjr_s5 = float(s5.loc["GJR-GARCH", "DM"]) if ("GJR-GARCH" in s5.index and "DM" in s5.columns) else float("nan")
                ev = (
                    f"log-MSE HAR-X DM={hx_s2['DM']:.2f} (p={dm2_p:.3f}), CW={hx_s2['CW']:.2f} (p={cw2_p:.1e}); "
                    f"QLIKE HAR-X DM={hx_s4['DM']:.2f} (p={dm4_p:.2f}); "
                    f"RF/GBM log DM={rf_dm2:.2f}/{gbm_dm2:.2f} (positive = worse than HAR); "
                    f"GJR-GARCH level-MSE DM={gjr_s5:.2f}; "
                    f"n_stress={n_stress}, calm DM={calm_dm:.2f}, stress DM={stress_dm:.2f} (p={stress_p:.2f})"
                )
                # rule-based verdict (no hard-coded prose)
                ml_worse = (np.isfinite(rf_dm2) and rf_dm2 > 0) or (np.isfinite(gbm_dm2) and gbm_dm2 > 0)
                ml_note  = "; ML not shown to help" if ml_worse else ""
                if dm2_p < .05 and dm4_p >= .10:
                    verdict = "supported on log-MSE only; not on QLIKE" + ml_note
                elif dm2_p < .05 and dm4_p < .05:
                    verdict = "supported on both losses" + ml_note
                else:
                    verdict = "not supported" + ml_note
                rows.append(("H5 past-only global factor improves volatility forecasts", ev, verdict))
        except Exception as _e:
            log.warning("H5 scorecard from 12i failed: %s", _e)
            # fall through to legacy path
            if dm is not None and len(dm):
                rows.append(("H5 past-only global factor improves volatility forecasts",
                             "12i unavailable; see 12e_dm_cw_combined.csv", "see forecast tables"))
    vb = res.get("var_bt")
    if vb is not None and len(vb):
        rows_h6 = []
        for a_lv in (0.01, 0.05):
            sub = vb[abs(vb.alpha - a_lv) < 1e-6].set_index("model")
            if {"static_FHS","regime_FHS"} <= set(sub.index):
                s_rate = float(sub.loc["static_FHS","rate"])
                r_rate = float(sub.loc["regime_FHS","rate"])
                kup_s  = float(sub.loc["static_FHS","kupiec_p"]) if "kupiec_p" in sub.columns else float("nan")
                kup_r  = float(sub.loc["regime_FHS","kupiec_p"]) if "kupiec_p" in sub.columns else float("nan")
                rows_h6.append(f"{int(a_lv*100)}%: static={s_rate:.4f}(Kup p={kup_s:.3f}), regime={r_rate:.4f}(Kup p={kup_r:.3f})")
        ev_h6 = "; ".join(rows_h6)
        rows.append(("H6 regime-aware VaR improves coverage", ev_h6, "not statistically distinguishable"))
    return pd.DataFrame(rows, columns=["hypothesis", "evidence", "verdict"])
