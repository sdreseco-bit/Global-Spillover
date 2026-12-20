"""Orchestrates the full research pipeline. Usage: python src/run_all.py [--quick]"""
from __future__ import annotations
import sys, time, logging, traceback, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # pin native thread pools before heavy imports
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import rconfig as C, diagnostics as DG, models as M

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
log = logging.getLogger("run_all")
QUICK = "--quick" in sys.argv
if QUICK: C.MC_REPS, C.BOOT_REPS, C.REFIT_EVERY = 19, 49, 250
SEED = getattr(C, "SEED", 20261212)
np.random.seed(SEED); log.info("seed=%s quick=%s", SEED, QUICK)

# ---- resumable execution --------------------------------------------------
# `--only step1,step2`  runs just those steps (comma or space separated).
# `--fresh`            clears persisted per-step status parts first.
# Every executed step writes outputs/tables/status_parts/<idx>_<step>.json so a
# chunked sequence of runs still yields one complete 00_run_status.csv.
import json
ONLY: set[str] = set()
if "--only" in sys.argv:
    _i = sys.argv.index("--only") + 1; _toks: list[str] = []
    while _i < len(sys.argv) and not sys.argv[_i].startswith("--"):
        _toks.append(sys.argv[_i]); _i += 1
    ONLY = {p for t in _toks for p in t.split(",") if p}
PARTS = C.TAB.parent / "status_parts"; PARTS.mkdir(parents=True, exist_ok=True)
if "--fresh" in sys.argv:
    for _f in PARTS.glob("*.json"): _f.unlink()
ORDER = ["01_descriptives", "02_unit_roots", "03_perron", "04_bai_perron",
         "05_mean_variance_equations", "06_garch_arx_markov", "07_var_irf_granger",
         "08_local_projections", "09_connectedness", "10_garch_dcc",
         "11_cointegration", "12_forecasting", "13_risk_hedging", "14_summary"]

RES: dict = {}; STATUS = []

def save(df, name, index=True, lag=None):
    if isinstance(df, pd.Series): df = df.to_frame()
    out = df.copy()
    _lag = lag if lag is not None else C.STRESS_LAG
    out.insert(0, "_lag", _lag)
    out.to_csv(C.TAB / f"{name}.csv", index=index, encoding="utf-8-sig")
    # Also save to the per-lag subfolder without the _lag column (cleaner for reading)
    lag_dir = C.TAB / f"lag{_lag}"
    lag_dir.mkdir(exist_ok=True)
    df.to_csv(lag_dir / f"{name}.csv", index=index, encoding="utf-8-sig")
    log.info("saved %s lag=%s (%s)", name, _lag, df.shape)

def step(name):
    def deco(fn):
        if ONLY and name not in ONLY:
            STATUS.append((name, "skipped", 0.0)); log.info("skip %s (--only)", name); return fn
        t = time.time()
        try: fn(); STATUS.append((name, "ok", round(time.time() - t, 1))); _st = "ok"
        except Exception as e:
            log.error("STEP %s FAILED: %s", name, e); log.debug(traceback.format_exc())
            STATUS.append((name, f"FAILED: {e}", round(time.time() - t, 1))); _st = f"FAILED: {e}"
        try:
            idx = ORDER.index(name) if name in ORDER else 99
            (PARTS / f"{idx:02d}_{name}.json").write_text(
                json.dumps({"step": name, "status": _st, "seconds": round(time.time() - t, 1)}))
        except Exception as _e: log.warning("status part write failed: %s", _e)
        return fn
    return deco

def fig_save(name): plt.tight_layout(); plt.savefig(C.FIG / f"{name}.png", dpi=140); plt.close()

# ------------------------------------------------------------------ 0. data
panel = M.load_panel(); d = M.build_dataset(panel)
gfc, load, expl = M.build_gfc(d); R = M.india_dataset(d, gfc)
save(load.to_frame(), "gfc_loadings"); save(gfc.to_frame(), "gfc_series")
log.info("panel %s | GFC explains %.1f%% | India dataset %s", panel.shape, 100 * expl, R.shape)
log.info("HEADER lag=%s dates=%s/%s obs=%d seed=%d py=%s arch=%s sm=%s sk=%s",
         C.STRESS_LAG, getattr(C, "START", "n/a"), getattr(C, "END", "n/a"), len(panel),
         C.SEED, __import__('sys').version.split()[0],
         __import__('arch').__version__,
         __import__('statsmodels').__version__,
         __import__('sklearn').__version__)
weekly = lambda s, how="sum": getattr(s.resample("W-FRI"), how)().dropna()

@step("01_descriptives")
def _():
    keep = [c for c in d if c.endswith("_ret")] + [c for c in ("dUS10Y", "dVIX") if c in d]
    ret = d[list(dict.fromkeys(keep))].copy(); ret["GFC"] = gfc
    lev = d[[c for c in ("US10Y", "VIX", "STLFSI4", "SPREAD_10Y2Y", "FEDFUNDS") if c in d]]
    save(DG.descriptives(ret), "01a_descriptives_returns"); save(DG.descriptives(lev), "01b_descriptives_levels")
    save(DG.ts_dependence(ret[[c for c in ret if c.endswith("_ret")]]), "01c_ljungbox_arch")
    for sub, (a, b) in C.SUBPERIODS.items(): save(DG.descriptives(ret.loc[a:b, [f"{C.INDIA}_ret", "SPY_ret", "GFC"]].dropna(how="all")), f"01d_descriptives_{sub}")

@step("02_unit_roots")
def _():
    lv = {f"ln_{c[:-6]}": np.log(panel[c].dropna()) for c in panel.columns if c.endswith("_close")}
    for c in ("US10Y", "VIX", "STLFSI4", "SPREAD_10Y2Y"):
        if c in panel: lv[c] = panel[c].dropna()
    if "USDINR" in panel: lv["ln_USDINR"] = np.log(panel["USDINR"].dropna())
    save(DG.unit_root_table(lv), "02a_unit_root_levels")
    fd = {k + "_d1": v.diff().dropna() for k, v in lv.items()}; fd["GFC"] = gfc
    save(DG.unit_root_table(fd), "02b_unit_root_first_differences")

@step("03_perron")
def _():
    rows = []; ser = {}
    for nm, s in (("ln_NIFTY", np.log(panel[f"{C.INDIA}_close"].dropna())), ("ln_SPY", np.log(panel["SPY_close"].dropna())),
                  ("ln_USDINR", np.log(panel["USDINR"].dropna()) if "USDINR" in panel else None), ("US10Y", panel.get("US10Y")), ("VIX", panel.get("VIX"))):
        if s is not None: ser[nm] = weekly(s, "last")
    for nm, y in ser.items():
        r = DG.perron_test(y.values, "C", tb=None, step=3); r.update(series=nm, break_type="unknown (Perron 1997 IO)", break_date=str(y.index[r["break_idx"]].date())); rows.append(r)
        for ev, dt in C.BREAK_DATES.items():
            tb = int(y.index.searchsorted(pd.Timestamp(dt)))
            if 20 < tb < len(y) - 20:
                for mod in ("A", "C"):
                    r = DG.perron_test(y.values, mod, tb=tb); r.update(series=nm, break_type=f"known: {ev}", break_date=dt); rows.append(r)
    save(pd.DataFrame(rows).set_index(["series", "break_type", "model"]), "03_perron_unit_root_with_breaks")

def _bp(name, y, X=None, Xnames=None):
    ix = y.index; out = DG.bai_perron(y.values, None if X is None else X.values, index=ix)
    t = out["table"].copy(); t["break_dates"] = t.break_idx.apply(lambda l: [str(ix[i].date()) for i in l]); save(t.drop(columns="break_idx"), f"04_baiperron_{name}")
    return out, dict(series=name, T=out["T"], supF_1v0=out["supF_1_vs_0"], boot_p=out["supF_1_boot_p"], m_BIC=out["m_bic"], m_LWZ=out["m_lwz"],
                     breaks_BIC=";".join(out["breaks_bic"]), breaks_LWZ=";".join(out["breaks_lwz"]))

@step("04_bai_perron")
def _():
    summ = []; W = {}
    W["NIFTY_wk_return_mean"] = weekly(d[f"{C.INDIA}_ret"].dropna() * 100)
    W["NIFTY_wk_log_realised_var"] = np.log(weekly((d[f"{C.INDIA}_ret"].dropna() * 100) ** 2) + 1e-8)
    W["SPY_wk_log_realised_var"] = np.log(weekly((d["SPY_ret"].dropna() * 100) ** 2) + 1e-8)
    W["GFC_wk_mean"] = weekly(gfc, "mean")
    for c in ("US10Y", "VIX", "STLFSI4"):
        if c in panel: W[f"{c}_level"] = weekly(panel[c].dropna(), "mean")
    if "USDINR" in panel: W["ln_USDINR_level"] = weekly(np.log(panel["USDINR"].dropna()), "mean")
    for nm, y in W.items():
        try: summ.append(_bp(nm, y)[1])
        except Exception as e: log.warning("BP %s: %s", nm, e)
    wk = pd.DataFrame({"y": weekly(R["y"]), "G": weekly(R["GFC_l"])}).dropna()
    out, s = _bp("regression_NIFTY_on_GFC", wk["y"], sm.add_constant(wk[["G"]]), ["const", "G"]); summ.append(s)
    br = out["table"].loc[out["m_bic"], "break_idx"]
    save(DG.regime_coefficients(wk["y"].values, sm.add_constant(wk[["G"]]).values, ["const", "G"], br, wk.index), "04_baiperron_regime_coefficients", index=False)
    save(pd.DataFrame(summ).set_index("series"), "04_baiperron_summary")
    fig, ax = plt.subplots(len(W), 1, figsize=(9, 2.2 * len(W)), sharex=False)
    for a, (nm, y) in zip(np.atleast_1d(ax), W.items()):
        a.plot(y.index, y.values, lw=.7); a.set_title(nm, fontsize=8)
        r = next((x for x in summ if x["series"] == nm), None)
        for b_ in (r["breaks_BIC"].split(";") if r and r["breaks_BIC"] else []): a.axvline(pd.Timestamp(b_), color="r", ls="--", lw=.8)
    fig_save("04_structural_breaks")

@step("05_mean_variance_equations")
def _():
    res, w, D = M.mean_equation(R); save(M.coef_table(res, "mean"), "05a_mean_equation"); save(w, "05a_mean_wald")
    save(pd.Series({**DG.ols_diagnostics(sm.OLS(D["y"], sm.add_constant(D.drop(columns="y"))).fit()), **DG.stability_tests(sm.OLS(D["y"], sm.add_constant(D.drop(columns="y"))).fit())}, name="value"), "05b_mean_diagnostics")
    save(DG.chow_tests(D["y"], D.drop(columns="y"), C.BREAK_DATES), "05c_chow_known_breaks"); RES["mean_wald"] = w
    res2, w2, D2 = M.variance_equation(R); save(M.coef_table(res2, "log-variance"), "05d_variance_equation"); save(w2, "05d_variance_wald")
    ols2 = sm.OLS(D2["lnV"], sm.add_constant(D2.drop(columns="lnV"))).fit()
    save(pd.Series({**DG.ols_diagnostics(ols2), **DG.stability_tests(ols2)}, name="value"), "05e_variance_diagnostics")
    for lab, mask in (("calm", R["S_l"] == 0), ("stress", R["S_l"] == 1)):
        Z = R.loc[mask, ["y", "GFC_l", "dUS10Y_l", "dVIX_l"]].dropna()
        if len(Z) > 100: save(M.coef_table(M.hac(Z["y"], sm.add_constant(Z.drop(columns="y"))), f"mean|{lab}"), f"05f_mean_{lab}")
    for sub, (a, b) in C.SUBPERIODS.items():
        Z = R.loc[a:b, ["y", "GFC_l", "dUS10Y_l", "dVIX_l"]].dropna()
        if len(Z) > 100: save(M.coef_table(M.hac(Z["y"], sm.add_constant(Z.drop(columns="y"))), f"mean|{sub}"), f"05g_mean_{sub}")

@step("06_garch_arx_markov")
def _():
    save(M.gjr_garch_arx(R), "06a_gjr_garch_arx")
    s, P, dur = M.markov_regimes(R); save(s, "06b_markov_params", index=False); save(dur.to_frame(), "06b_markov_durations")
    P.to_csv(C.TAB / "06b_markov_smoothed_probs.csv")

@step("07_var_irf_granger")
def _():
    res, irf, gr, diag, cols = M.var_block(d); save(gr, "07a_granger_to_NIFTY", index=False); save(pd.Series(diag, name="value"), "07b_var_diagnostics")
    save(pd.DataFrame(res.params), "07c_var_coefficients")
    for imp in [c for c in cols if c != f"{C.INDIA}_ret"][:4]:
        try: irf.plot(orth=True, impulse=imp, response=f"{C.INDIA}_ret"); fig_save(f"07_irf_{imp}_to_NIFTY")
        except Exception: plt.close("all")
    f = res.fevd(10); save(pd.DataFrame(f.decomp[cols.index(f"{C.INDIA}_ret")], columns=cols, index=range(1, 11)), "07d_fevd_NIFTY")

@step("08_local_projections")
def _():
    lp = M.local_projections(R, d); save(lp, "08a_local_projections", index=False); save(M.stress_scenario(lp), "08b_stress_scenario_UST10Y", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for a, tgt in zip(ax, ("y", "usdinr")):
        for term, col in (("dUS10Y_l", "C0"), ("shockxS", "C3")):
            z = lp[(lp.target == tgt) & (lp.term == term)]
            if len(z): a.plot(z.h, z.coef, color=col, label=term); a.fill_between(z.h, z.lo, z.hi, color=col, alpha=.15)
        a.axhline(0, color="k", lw=.5); a.set_title(f"cumulative {tgt} response to +1pp US10Y"); a.legend(fontsize=7)
    fig_save("08_local_projections")

@step("09_connectedness")
def _():
    X = M.connect_data(d); tab, tsi, p = M.connectedness(X); save(tab, "09a_connectedness_table"); save(pd.DataFrame([dict(TSI=tsi, var_lags=p, n=len(X))]), "09a_connectedness_total", index=False)
    cp = M.connectedness_by_period(X); save(cp, "09b_connectedness_by_period", index=False); RES["connect_period"] = cp
    roll = M.rolling_connectedness(X, p); save(roll, "09c_connectedness_rolling")

    # ---- set sensitivity -------------------------------------------------------
    # Every non-India series is lagged one day regardless of asset class.
    # VIX closes with the US market; BTC/ETH close after India's session.
    # Mixing lagged US ETFs with unlagged dVIX or crypto recreates the
    # timestamp misalignment that produced the SPY artefact before Task 1.
    india_col = f"{C.INDIA}_ret"

    def _col(c):
        if c == "d_VIX":
            return "dVIX" if "dVIX" in d else ("d_VIX" if "d_VIX" in d else c)
        if f"{c}_ret" in d:
            return f"{c}_ret"
        return c

    def _frame(names):
        cols = [_col(c) for c in names]
        miss = [c for c in cols if c not in d]
        if miss: log.warning("connectedness set missing columns: %s", miss)
        Xi = d[[c for c in cols if c in d]].copy()
        # Lag every column that is not the India anchor
        for c in Xi.columns:
            if c != india_col:
                Xi[c] = Xi[c].shift(1)
        return Xi.dropna()

    base_names = list(C.CONNECT_SET)
    no_eem_names = [c for c in base_names if c != "EEM"]
    Xc = _frame(base_names + ["BTC", "ETH"])
    sets_X = {
        "base":                 _frame(base_names),
        "plus_crypto":          Xc,
        "base_on_crypto_dates": _frame(base_names).loc[Xc.index],
        "plus_dVIX":            _frame(base_names + ["d_VIX"]),
        "no_EEM":               _frame(no_eem_names),
    }
    sens = []
    for nm, Xi in sets_X.items():
        try:
            tab_i, tsi_i, p_i = M.connectedness(Xi)
            k = india_col
            sens.append(dict(set=nm, series=";".join(Xi.columns), n=len(Xi), TSI=tsi_i, var_p=p_i,
                             India_net=tab_i.loc[k, "net"], India_from=tab_i.loc[k, "from_others"],
                             India_to=tab_i.loc[k, "to_others"]))
        except Exception as e:
            log.warning("connectedness set %s failed: %s", nm, e)
    save(pd.DataFrame(sens), "09e_connectedness_sets", index=False)

    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True); roll["TSI"].plot(ax=ax[0], lw=.8, title="Total spillover index"); roll["India_net"].plot(ax=ax[1], lw=.8, title="India net spillover (to - from)")
    ax[1].axhline(0, color="k", lw=.5)
    for ev, dt in C.BREAK_DATES.items(): ax[0].axvline(pd.Timestamp(dt), color="r", ls=":", lw=.7)
    fig_save("09_rolling_connectedness")

    # Cholesky-ordered robustness: US block first, NIFTY last
    # This pins the direction of contemporaneous correlation that the
    # generalised FEVD treats symmetrically.
    try:
        from statsmodels.tsa.api import VAR as _VAR
        X_chol = sets_X["base"].copy()
        us_first = [c for c in X_chol.columns if c != india_col] + [india_col]
        X_chol = X_chol[us_first].dropna()
        p_chol = max(int(_VAR(X_chol.values).select_order(maxlags=C.VAR_MAXLAG).selected_orders["aic"]), 1)
        res_chol = _VAR(X_chol.values).fit(p_chol, trend="c")
        f_chol = res_chol.fevd(C.FEVD_H)
        india_idx = us_first.index(india_col)
        chol_decomp = pd.DataFrame(
            f_chol.decomp[india_idx], columns=us_first, index=range(1, C.FEVD_H + 1))
        chol_decomp.index.name = "horizon"
        save(chol_decomp, "09f_connectedness_cholesky_fevd")
        # Also add a Cholesky summary row to the sets table
        chol_from = float(100 * (1 - f_chol.decomp[india_idx][-1, india_idx]))
        chol_to   = float(100 * sum(f_chol.decomp[j][-1, india_idx]
                                    for j in range(len(us_first)) if j != india_idx))
        chol_net  = chol_to - chol_from
        sens.append(dict(set="cholesky_US_first", series=";".join(us_first),
                         n=len(X_chol), TSI=float("nan"), var_p=p_chol,
                         India_net=chol_net, India_from=chol_from, India_to=chol_to))
        log.info("Cholesky (US-first) India net = %.1f  from = %.1f  to = %.1f",
                 chol_net, chol_from, chol_to)
        # Resave 09e with the Cholesky row appended
        save(pd.DataFrame(sens), "09e_connectedness_sets", index=False)
    except Exception as _e:
        log.warning("Cholesky robustness skipped: %s", _e)

    # ---- block-bootstrap CIs for TSI and India net (base set) ----
    try:
        bs = M.bootstrap_connectedness(sets_X["base"], B=500, block=20)
        save(pd.DataFrame([bs]), "09g_connectedness_bootstrap", index=False)
        log.info("Bootstrap B=%d block=%d: TSI %.2f [%.2f, %.2f] | India net %.2f [%.2f, %.2f]",
                 bs["B"], bs["block"], bs["TSI"], bs["TSI_ci_low"], bs["TSI_ci_high"],
                 bs["India_net"], bs["India_net_ci_low"], bs["India_net_ci_high"])

        # Bootstrap by sub-period and event window
        bs_rows = []
        X_base = sets_X["base"]
        for nm, (a, b) in {**C.SUBPERIODS, **C.EVENTS}.items():
            s = X_base.loc[a:b]
            if len(s) < 150:
                bs_rows.append(dict(window=nm, n=len(s), note="n<150 skipped"))
                log.info("Bootstrap window %s: n=%d < 150, skipped", nm, len(s))
                continue
            try:
                r = M.bootstrap_connectedness(s, B=500, block=20)
                r["window"] = nm
                bs_rows.append(r)
                log.info("Bootstrap %s: n=%d TSI %.2f [%.2f, %.2f] India_net %.2f [%.2f, %.2f]",
                         nm, r["n"], r["TSI"], r["TSI_ci_low"], r["TSI_ci_high"],
                         r["India_net"], r["India_net_ci_low"], r["India_net_ci_high"])
            except Exception as _e:
                log.warning("Bootstrap window %s failed: %s", nm, _e)
        for setname, Xs in sets_X.items():
            try:
                r = M.bootstrap_connectedness(Xs, B=500, block=20)
                r["window"] = f"full:{setname}"
                bs_rows.append(r)
                log.info("Bootstrap full:%s TSI %.2f India_net %.2f", setname, r["TSI"], r["India_net"])
            except Exception as _e:
                log.warning("Bootstrap full:%s failed: %s", setname, _e)
        pd.DataFrame(bs_rows).to_csv(C.TAB / "09g_bootstrap_ci_by_window.csv", index=False)
        log.info("Wrote 09g_bootstrap_ci_by_window.csv rows=%d", len(bs_rows))
    except Exception as _e:
        log.warning("Connectedness bootstrap skipped: %s", _e)

    # ---- smoke checks ----
    _n = tab["net"].sort_values()
    log.info("Connectedness net (sorted):\n%s", _n.to_string())
    if f"SPY_ret" in tab.index:
        spynet = float(tab.loc["SPY_ret", "net"])
        if spynet < -40:
            log.warning("SPY net = %.1f — still extreme; alignment may need review", spynet)
        else:
            log.info("SPY net = %.1f — alignment looks correct", spynet)
    _s09e = pd.read_csv(C.TAB / "09e_connectedness_sets.csv")
    # sets are distinct if either series composition OR sample size differs
    assert len(_s09e[["set","n"]].drop_duplicates()) == len(_s09e), "SMOKE: duplicate (set,n) rows in 09e"
    log.info("Smoke check 09e passed: %d sets, n values: %s", len(_s09e), _s09e["n"].tolist())

@step("10_garch_dcc")
def _():
    cols = [f"{c}_ret" for c in C.DCC_SET if f"{c}_ret" in d]; gp, z, vol = M.garch_all(d[cols]); save(gp, "10a_gjr_garch_marginals")
    z.to_csv(C.TAB / "10a_std_resid.csv"); par, corr = M.dcc(z); save(pd.DataFrame([par]), "10b_dcc_params", index=False)
    pairs = [c for c in corr.columns if c.startswith(f"{C.INDIA}_ret|") or c.endswith(f"|{C.INDIA}_ret")]; corr[pairs].to_csv(C.TAB / "10c_dcc_india_pairs.csv")
    corr[pairs].plot(figsize=(9, 3.8), lw=.7, title="DCC correlations of NIFTY with global markets"); fig_save("10_dcc_india")
    S = R["S_l"].reindex(corr.index).ffill()
    save(corr[pairs].groupby(S.values).mean().T.rename(columns={0.0: "calm", 1.0: "stress"}), "10d_dcc_by_stress_regime")

@step("11_cointegration")
def _():
    j, eg = M.cointegration_pre_post(d); save(j, "11a_johansen", index=False); save(eg, "11b_engle_granger", index=False); RES["johansen"] = j

@step("12_forecasting")
def _():
    # --- CW sign smoke test on simulated data (logged, not saved) ---
    _rng = np.random.default_rng(42)
    _T = 500
    _y  = pd.Series(_rng.normal(0, 1, _T))
    _f0 = pd.Series(_rng.normal(0, 1.2, _T))   # benchmark: noisier
    _f1 = pd.Series(_rng.normal(0, 0.5, _T))   # alternative: genuinely better
    _cw_sim = M.clark_west(_y, _f0, _f1)
    log.info("CW smoke test (alt is truly better): CW=%.3f p_one=%.4f beats_bench=%s",
             _cw_sim["CW_stat"], _cw_sim["p_one_sided"], _cw_sim["beats_bench"])
    assert _cw_sim["CW_stat"] > 0 and _cw_sim["p_one_sided"] < 0.10, \
        f"CW sign wrong on simulated data: stat={_cw_sim['CW_stat']:.3f}"
    log.info("CW sign convention verified: positive stat = alt is better")

    loss, dm_legacy, strs, P = M.forecast_horse_race(R, d)
    save(loss, "12a_forecast_loss", index=False)
    save(strs, "12c_loss_by_regime", index=False)
    P.to_csv(C.TAB / "12d_forecasts.csv")

    # Reload from disk so DM and CW use EXACTLY the same rows
    Pfile = pd.read_csv(C.TAB / "12d_forecasts.csv", index_col=0, parse_dates=True)
    Pfile["y"] = R["lnV"].reindex(Pfile.index)

    combined = M.compare_common_window(
        Pfile, bench="HAR",
        alts=("HAR-X", "RF", "GBM", "GJR-GARCH"),
        regimes=R["S_l"])
    save(combined, "12e_dm_cw_combined", index=False)
    log.info("DM/CW combined table:\n%s", combined.to_string(index=False))

    RES["dm"] = combined   # log-scale losses; matches src/audit_v2.py task `units`
    _aud = C.TAB / "12f_dm_cw_audit.csv"
    if _aud.exists():
        try:
            RES["audit12f"] = pd.read_csv(_aud)
        except Exception as _e:
            log.warning("12f audit hydrate failed: %s", _e)

@step("13_risk_hedging")
def _():
    vb, paths = M.var_backtest(R); save(vb, "13a_var_backtest", index=False); RES["var_bt"] = vb
    save(M.hedging(d), "13b_hedging", index=False)

@step("14_summary")
def _():
    # hydrate RES from persisted tables when earlier steps ran in a previous process
    _lag_dir = C.TAB / f"lag{C.STRESS_LAG}"
    _files = {
        "mean_wald":      (_lag_dir / "05a_mean_wald.csv",         dict(index_col=0)),
        "connect_period": (_lag_dir / "09b_connectedness_by_period.csv", {}),
        "johansen":       (_lag_dir / "11a_johansen.csv",          {}),
        "dm":             (C.TAB    / "12e_dm_cw_combined.csv",    {}),
        "boot":           (C.TAB    / "09g_connectedness_bootstrap_ci.csv", {}),
        "var_bt":         (_lag_dir / "13a_var_backtest.csv",       {}),
    }
    # i12 is read inside summarise() directly from C.TAB / "12i_three_specs.csv"
    for _k, (_fpath, _kw) in _files.items():
        if _k not in RES and _fpath.exists():
            try:
                _df = pd.read_csv(_fpath, **_kw)
                # lag-stamp check
                if "_lag" in _df.columns:
                    lags_found = set(_df["_lag"].dropna().unique())
                    if lags_found and not lags_found <= {C.STRESS_LAG, str(C.STRESS_LAG)}:
                        raise ValueError(f"{_fpath.name}: lag stamp {lags_found} != {C.STRESS_LAG}")
                    _df = _df.drop(columns=["_lag"])
                RES[_k] = _df
            except Exception as _e: log.warning("hydrate %s failed: %s", _k, _e)
    sc = M.summarise(RES); save(sc, "14_hypothesis_scorecard", index=False)

_rows = []
for _f in sorted(PARTS.glob("*.json")):
    try: _rows.append(json.loads(_f.read_text()))
    except Exception: pass
if not _rows: _rows = [{"step": s, "status": st, "seconds": sc} for s, st, sc in STATUS]
pd.DataFrame(_rows, columns=["step", "status", "seconds"]).to_csv(C.TAB / "00_run_status.csv", index=False)
print(pd.DataFrame(_rows, columns=["step", "status", "seconds"]).to_string(index=False))
sys.exit(1 if any(str(r.get("status")) not in ("ok", "skipped") for r in _rows) else 0)
