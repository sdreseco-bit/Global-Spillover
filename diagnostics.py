"""Descriptives, unit-root, structural-break and stability diagnostics."""
from __future__ import annotations
import logging
import warnings
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews, acf
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.stats import diagnostic as dg
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor
import rconfig as C

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- 1-D guards
def _as_1d(x) -> np.ndarray:
    """Coerce a series-like object to a clean finite 1-D float array.
    A single-column 2-D frame is ravelled; anything genuinely multi-column
    raises instead of being silently concatenated."""
    a = np.asarray(x, dtype=float)
    if a.ndim == 2 and 1 in a.shape:
        a = a.ravel()
    if a.ndim != 1:
        raise ValueError(f"expected 1-D series, got shape {a.shape}")
    return a[np.isfinite(a)]


def _safe(fn, *args, default=np.nan, label=""):
    try:
        return fn(*args)
    except Exception as e:
        log.warning("ts_dependence %s failed: %s", label, e)
        return default


# ---------------------------------------------------------------- descriptives
def descriptives(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c].replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) < 8: continue
        jb, p = stats.jarque_bera(s)
        md = s.round(5).mode()
        rows.append(dict(variable=c, n=len(s), mean=s.mean(), median=s.median(),
                         mode=md.iloc[0] if len(md) else np.nan, min=s.min(), max=s.max(),
                         range=s.max() - s.min(), variance=s.var(), std=s.std(),
                         skewness=stats.skew(s), excess_kurtosis=stats.kurtosis(s),
                         JB=jb, JB_p=p, normal_at_5pct=bool(p > 0.05)))
    return pd.DataFrame(rows).set_index("variable")

def ts_dependence(df: pd.DataFrame, lags: int = 10) -> pd.DataFrame:
    """Ljung-Box on levels and squares + ARCH-LM per series.
    Every statistic receives a clean 1-D float array and failures are
    isolated per statistic, never per step."""
    rows = []
    for c in df.columns:
        y = _as_1d(df[c].replace([np.inf, -np.inf], np.nan).dropna())
        if len(y) < 50:
            continue
        yc = y - y.mean()
        r = {
            "variable": c,
            "LB_stat": _safe(lambda: dg.acorr_ljungbox(y, lags=[lags], return_df=True).iloc[0, 0],
                             label=f"{c} LB{lags}"),
            "LB_p": _safe(lambda: dg.acorr_ljungbox(y, lags=[lags], return_df=True).iloc[0, 1],
                          label=f"{c} LB{lags} p"),
            "LB_sq_stat": _safe(lambda: dg.acorr_ljungbox(y ** 2, lags=[lags], return_df=True).iloc[0, 0],
                                label=f"{c} LBsq{lags}"),
            "LB_sq_p": _safe(lambda: dg.acorr_ljungbox(y ** 2, lags=[lags], return_df=True).iloc[0, 1],
                             label=f"{c} LBsq{lags} p"),
            "ARCH_LM": _safe(lambda: dg.het_arch(yc, nlags=lags)[0], label=f"{c} ARCHLM{lags}"),
            "ARCH_LM_p": _safe(lambda: dg.het_arch(yc, nlags=lags)[1], label=f"{c} ARCHLM{lags} p"),
        }
        rows.append(r)
    return pd.DataFrame(rows).set_index("variable")

# ---------------------------------------------------------------- unit roots
def pp_test(y, trend="c", lags=None):
    """Phillips-Perron Z(t) (Newey-West/Bartlett long-run variance); MacKinnon p-values."""
    y = np.asarray(y, float); T0 = len(y); Y = y[1:]; T = len(Y)
    cols = [np.ones(T)] + ([np.arange(1, T + 1, dtype=float)] if trend == "ct" else []) + [y[:-1]]
    X = np.column_stack(cols); k = X.shape[1]; idx = k - 1
    b = np.linalg.lstsq(X, Y, rcond=None)[0]; u = Y - X @ b
    s2 = u @ u / (T - k); g0 = u @ u / T
    l = lags if lags is not None else int(np.floor(4 * (T / 100) ** (2 / 9)))
    lam2 = g0 + 2 * sum((1 - j / (l + 1)) * (u[j:] @ u[:-j]) / T for j in range(1, l + 1))
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[idx, idx]); t = (b[idx] - 1) / se
    z = np.sqrt(g0 / lam2) * t - 0.5 * (lam2 - g0) / np.sqrt(lam2) * (T * se / np.sqrt(s2))
    return z, float(mackinnonp(z, regression=trend, N=1))

def unit_root_table(series: dict[str, pd.Series], za_max_obs: int = 2500) -> pd.DataFrame:
    rows = []
    for name, s in series.items():
        y = s.replace([np.inf, -np.inf], np.nan).dropna().values.astype(float)
        if len(y) < 60: continue
        r = {"series": name, "n": len(y)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tr, lab in (("c", "const"), ("ct", "trend")):
                a = adfuller(y, regression=tr, autolag="AIC"); r[f"ADF_{lab}"] = a[0]; r[f"ADF_{lab}_p"] = a[1]
                pstat, pp = pp_test(y, tr); r[f"PP_{lab}"] = pstat; r[f"PP_{lab}_p"] = pp
                try:
                    ks = kpss(y, regression=tr, nlags="auto"); r[f"KPSS_{lab}"] = ks[0]; r[f"KPSS_{lab}_p"] = ks[1]
                except Exception: pass
            try:
                yy = y if len(y) <= za_max_obs else y[:: int(np.ceil(len(y) / za_max_obs))]
                za = zivot_andrews(yy, regression="ct", autolag="AIC", trim=C.TRIM)
                r["ZA_stat"], r["ZA_p"], r["ZA_break_idx"] = za[0], za[1], int(za[4])
            except Exception: pass
        r["verdict"] = ("stationary I(0)" if (r["ADF_const_p"] < .05 and r["PP_const_p"] < .05)
                        else "unit root / non-stationary")
        rows.append(r)
    return pd.DataFrame(rows).set_index("series")

# ---------------------------------------------------------------- Perron-type tests
def _perron_t(y, tb, model, k):
    T = len(y); dy = np.diff(y); t = np.arange(T)
    DU = (t > tb).astype(float); DT = np.where(t > tb, t - tb, 0.0); DTB = (t == tb + 1).astype(float)
    ts = np.arange(k + 1, T)
    cols = [np.ones(len(ts)), t[ts].astype(float)]
    if model in ("A", "C"): cols.append(DU[ts])
    if model in ("B", "C"): cols.append(DT[ts])
    if model in ("A", "C"): cols.append(DTB[ts])
    cols.append(y[ts - 1]); idx = len(cols) - 1
    cols += [dy[ts - 1 - i] for i in range(1, k + 1)]
    X = np.column_stack(cols); Y = dy[ts - 1]
    b, *_ = np.linalg.lstsq(X, Y, rcond=None); u = Y - X @ b
    s2 = u @ u / (len(Y) - X.shape[1])
    try: se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[idx, idx])
    except np.linalg.LinAlgError: return np.nan
    return b[idx] / se

def perron_test(y, model="C", tb=None, k=None, step=1, reps=None, seed=C.SEED):
    """Perron (1989) known-break / Perron (1997) unknown-break innovational-outlier unit-root test.
    tb=None -> break date chosen to minimise t(alpha). Critical values by Monte Carlo (random walk null)."""
    y = np.asarray(y, float); T = len(y); reps = C.MC_REPS if reps is None else reps
    if k is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); k = int(adfuller(y, regression="ct", autolag="AIC", maxlag=8)[2])
    lo, hi = int(C.TRIM * T), int((1 - C.TRIM) * T)
    grid = [tb] if tb is not None else list(range(lo, hi, step))
    def stat(series, g):
        ts_ = [(_perron_t(series, b, model, k), b) for b in g]
        ts_ = [x for x in ts_ if np.isfinite(x[0])]
        return min(ts_)
    t_obs, b_hat = stat(y, grid)
    rng = np.random.default_rng(seed); sims = []
    sd = np.std(np.diff(y)); g_sim = grid if tb is not None else grid[:: max(1, len(grid) // 40)]
    for _ in range(reps):
        sims.append(stat(np.cumsum(rng.normal(0, sd, T)), g_sim)[0])
    cv = np.percentile(sims, [1, 5, 10]) if reps else [np.nan] * 3
    return dict(model=model, k=k, break_idx=int(b_hat), t_alpha=t_obs, cv1=cv[0], cv5=cv[1], cv10=cv[2],
                reject_unit_root_5pct=bool(t_obs < cv[1]), reps=reps)

# ---------------------------------------------------------------- Bai-Perron
def _ssr_matrix(y, X, h):
    T, k = X.shape
    Cxx = np.zeros((T + 1, k, k)); Cxy = np.zeros((T + 1, k)); Cyy = np.zeros(T + 1)
    Cxx[1:] = np.cumsum(X[:, :, None] * X[:, None, :], axis=0)
    Cxy[1:] = np.cumsum(X * y[:, None], axis=0); Cyy[1:] = np.cumsum(y * y)
    S = np.full((T, T), np.inf)
    for i in range(T - h + 1):
        js = np.arange(i + h - 1, T)
        Sxx = Cxx[js + 1] - Cxx[i]; Sxy = Cxy[js + 1] - Cxy[i]; syy = Cyy[js + 1] - Cyy[i]
        beta = np.linalg.solve(Sxx + 1e-12 * np.eye(k), Sxy[:, :, None])[:, :, 0]
        S[i, js] = syy - np.einsum("ij,ij->i", beta, Sxy)
    return S

def _single_break_F(y, X, h):
    T, k = X.shape
    Cxx = np.zeros((T + 1, k, k)); Cxy = np.zeros((T + 1, k)); Cyy = np.zeros(T + 1)
    Cxx[1:] = np.cumsum(X[:, :, None] * X[:, None, :], axis=0)
    Cxy[1:] = np.cumsum(X * y[:, None], axis=0); Cyy[1:] = np.cumsum(y * y)
    s = np.arange(h, T - h + 1)
    def ssr(a, b):
        Sxx = Cxx[b] - Cxx[a]; Sxy = Cxy[b] - Cxy[a]; syy = Cyy[b] - Cyy[a]
        be = np.linalg.solve(Sxx + 1e-12 * np.eye(k), Sxy[..., None])[..., 0]
        return syy - np.einsum("...i,...i->...", be, Sxy)
    tot = ssr(np.zeros_like(s), s) + ssr(s, np.full_like(s, T))
    ssr0 = ssr(np.array(0), np.array(T)); j = np.argmin(tot)
    return float(((ssr0 - tot[j]) / k) / (tot[j] / (T - 2 * k))), int(s[j])

def bai_perron(y, X=None, index=None, max_breaks=None, trim=None, boot_reps=None, seed=C.SEED):
    """Bai & Perron (1998, 2003) global-minimisation multiple structural-change test
    (all coefficients change). Reports SSR, BIC, LWZ, sup F(m|0), sequential F(l+1|l),
    and a wild-bootstrap p-value for sup F(1|0) (compare others with BP 2003 tables)."""
    y = np.asarray(y, float); T = len(y)
    X = np.ones((T, 1)) if X is None else np.asarray(X, float).reshape(T, -1)
    k = X.shape[1]; trim = C.TRIM if trim is None else trim; h = max(int(np.floor(trim * T)), k + 2)
    M = min(C.MAX_BREAKS if max_breaks is None else max_breaks, T // h - 1)
    S = _ssr_matrix(y, X, h)
    f = np.full((M + 1, T + 1), np.inf); arg = np.zeros((M + 1, T + 1), int)
    for t in range(h, T + 1): f[0, t] = S[0, t - 1]
    for m in range(1, M + 1):
        for t in range((m + 1) * h, T + 1):
            ss = np.arange(m * h, t - h + 1); cand = f[m - 1, ss] + S[ss, t - 1]
            j = np.argmin(cand); f[m, t] = cand[j]; arg[m, t] = ss[j]
    def brk(m):
        out, t = [], T
        for mm in range(m, 0, -1): s = arg[mm, t]; out.append(int(s)); t = s
        return sorted(out)
    rows, ssr = [], f[:, T]
    for m in range(M + 1):
        p = (m + 1) * k + m
        bic = T * np.log(ssr[m] / T) + p * np.log(T)
        lwz = np.log(ssr[m] / (T - p)) + 0.299 * p * (np.log(T)) ** 1.1 / T
        supF = ((T - (m + 1) * k) / (m * k)) * (ssr[0] - ssr[m]) / ssr[m] if m else np.nan
        seq = np.nan
        if 0 < m < M + 1 and m <= M - 1 or m == 0:
            b = [0] + brk(m) + [T]; gains = []
            for a_, b_ in zip(b[:-1], b[1:]):
                if b_ - a_ >= 2 * h:
                    sp = np.arange(a_ + h, b_ - h + 1)
                    gains.append(S[a_, b_ - 1] - np.min(S[a_, sp - 1] + S[sp, b_ - 1]))
            if gains:
                g = max(gains); seq = (g / k) / ((ssr[m] - g) / (T - (m + 2) * k))
        rows.append(dict(breaks=m, SSR=ssr[m], BIC=bic, LWZ=lwz, supF_m_vs_0=supF, seqF_m1_vs_m=seq,
                         break_idx=brk(m) if m else []))
    tab = pd.DataFrame(rows).set_index("breaks")
    m_bic, m_lwz = int(tab.BIC.idxmin()), int(tab.LWZ.idxmin())
    F1, s1 = _single_break_F(y, X, h); p_boot = np.nan
    reps = C.BOOT_REPS if boot_reps is None else boot_reps
    if reps:
        rng = np.random.default_rng(seed); beta = np.linalg.lstsq(X, y, rcond=None)[0]
        fit = X @ beta; e = y - fit; ex = 0
        for _ in range(reps):
            ys = fit + e * rng.choice([-1.0, 1.0], T); ex += _single_break_F(ys, X, h)[0] >= F1
        p_boot = (ex + 1) / (reps + 1)
    def dates(ix): return [str(index[i].date()) if index is not None else i for i in ix]
    return dict(table=tab, m_bic=m_bic, m_lwz=m_lwz, breaks_bic=dates(brk(m_bic)) if m_bic else [],
                breaks_lwz=dates(brk(m_lwz)) if m_lwz else [], supF_1_vs_0=F1, supF_1_boot_p=p_boot,
                single_break_date=dates([s1])[0], trim=trim, h=h, T=T)

def regime_coefficients(y, X, names, breaks_idx, index):
    """OLS (HAC) coefficients within each Bai-Perron regime."""
    b = [0] + list(breaks_idx) + [len(y)]; rows = []
    for a_, b_ in zip(b[:-1], b[1:]):
        Xr = sm.add_constant(pd.DataFrame(X[a_:b_], columns=names)) if "const" not in names else pd.DataFrame(X[a_:b_], columns=names)
        r = sm.OLS(y[a_:b_], Xr).fit(cov_type="HAC", cov_kwds={"maxlags": C.HAC_LAGS})
        for nm in r.params.index:
            rows.append(dict(regime=f"{index[a_].date()}..{index[b_-1].date()}", variable=nm,
                             coef=r.params[nm], t=r.tvalues[nm], p=r.pvalues[nm], n=b_ - a_))
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- stability / OLS diagnostics
def chow_tests(y, X: pd.DataFrame, dates: dict[str, str]) -> pd.DataFrame:
    rows = []; Xa = sm.add_constant(X) if "const" not in X else X
    ssr_p = sm.OLS(y, Xa).fit().ssr; k = Xa.shape[1]
    for nm, d in dates.items():
        m = Xa.index >= pd.Timestamp(d)
        if m.sum() < 3 * k or (~m).sum() < 3 * k: continue
        s1 = sm.OLS(y[~m], Xa[~m]).fit().ssr; s2 = sm.OLS(y[m], Xa[m]).fit().ssr
        F = ((ssr_p - s1 - s2) / k) / ((s1 + s2) / (len(y) - 2 * k))
        rows.append(dict(event=nm, date=d, F=F, p=1 - stats.f.cdf(F, k, len(y) - 2 * k)))
    return pd.DataFrame(rows)

def stability_tests(res) -> dict:
    out = {}
    k = int(res.df_model + 1)
    try:
        cs = dg.breaks_cusumolsresid(res.resid, ddof=k); out["CUSUM_stat"], out["CUSUM_p"] = cs[0], cs[1]
    except Exception as e: out["CUSUM_err"] = str(e)
    try:
        rr = dg.recursive_olsresiduals(res, skip=max(k + 10, 20), alpha=0.95)
        w = np.asarray(rr[3], float); w = w[np.isfinite(w)]; cs2 = np.cumsum(w ** 2) / np.sum(w ** 2)
        line = np.arange(1, len(w) + 1) / len(w)
        out["CUSUMSQ_maxdev"] = float(np.max(np.abs(cs2 - line)))
        out["CUSUMSQ_crit5"] = float(1.358 / np.sqrt(len(w) / 2)); out["CUSUMSQ_stable_5pct"] = bool(out["CUSUMSQ_maxdev"] < out["CUSUMSQ_crit5"])
    except Exception as e: out["CUSUMSQ_err"] = str(e)
    try:
        hs = dg.breaks_hansen(res); out["Hansen_stat"] = float(hs[0])
    except Exception as e: out["Hansen_err"] = str(e)
    return out

def ols_diagnostics(res) -> dict:
    X = res.model.exog; out = {"DW": float(durbin_watson(res.resid))}
    for nm, fn in (("BG5", lambda: dg.acorr_breusch_godfrey(res, nlags=5)[:2]),
                   ("BP_het", lambda: dg.het_breuschpagan(res.resid, X)[:2]),
                   ("White", lambda: dg.het_white(res.resid, X)[:2]),
                   ("ARCH_LM5", lambda: dg.het_arch(res.resid, nlags=5)[:2]),
                   ("RESET", lambda: (lambda r: (float(r.statistic), float(r.pvalue)))(dg.linear_reset(res, power=2, use_f=True))),
                   ("JB_resid", lambda: stats.jarque_bera(res.resid))):
        try: a, b = fn(); out[nm], out[nm + "_p"] = float(a), float(b)
        except Exception: pass
    try:
        out["max_VIF"] = float(max(variance_inflation_factor(X, i) for i in range(1, X.shape[1])))
    except Exception: pass
    return out
