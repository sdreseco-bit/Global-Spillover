"""audit_v3.py - reconciliation + three loss specifications + HAR-X ablation on one common window.

Steps applied:
  1. NB cache: saved to TAB/_cache_NB.parquet; loaded on second run; --refresh forces recompute.
  2. 12j DM loss parenthesis fixed: dl = (bench)**2 - (alt)**2 (not ((bench-alt)**2)**2).
  3. Collinear GFC columns removed: GFC_COLS excludes GFC_pos_l; HAR+macro+recGFC (pipeline X)
     row asserted to match spec 2 exactly.
  4. GJR-GARCH added to all specs; spec 5 (level MSE debiased) added.
  5. --refresh flag: recomputes NB even if cache exists.

Writes (all in outputs/tables/):
  12h_reconcile.csv
  12i_three_specs.csv
  12j_harx_ablation.csv

Run from project root:
  python -u src/audit_v3.py           (uses cache on second run)
  python -u src/audit_v3.py --refresh (forces walk_forward recompute)
"""
from __future__ import annotations
import os, sys, traceback, argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).parent))
import audit_v2 as A, rconfig as C

TAB   = A.TAB
CACHE = TAB / "_cache_NB.parquet"   # rebuilt per lag; keyed by lag in run_one_lag.py

# kind, feature_set_key
KINDS: dict[str, tuple[str, str]] = {
    "HAR":        ("OLS", "F"),
    "HAR-X":      ("OLS", "X"),
    "RF":         ("RF",  "X"),
    "GBM":        ("GBM", "X"),
}


# ---------------------------------------------------------------- helpers
def qvec(f: np.ndarray, v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    r = (v + eps) / (f + eps)
    return r - np.log(r) - 1


def dm_vec(d: np.ndarray, lag: int = 5):
    """d = loss(bench) - loss(alt); positive d means alt is better.
    After negating _hac_t: DM < 0 means alt better (consistent with audit_v2.dm sign)."""
    t, T = A._hac_t(d, lag)
    t = -t
    p = float(2 * (1 - st.t.cdf(abs(t), T - 1))) if np.isfinite(t) else float("nan")
    return float(t), p


def qlike_masked(f: np.ndarray, v: np.ndarray, eps: float = 1e-12):
    f, v = np.asarray(f, float), np.asarray(v, float)
    m = np.isfinite(f) & np.isfinite(v) & (f > 0) & (v >= 0)
    return float(np.mean(qvec(f[m], v[m], eps))), int(m.sum())


def debias(f: pd.Series, y: pd.Series):
    """Expanding-mean error correction (past-only).
    Returns the corrected log-forecast and the expanding error variance."""
    e  = y - f
    b  = e.expanding(min_periods=100).mean().shift(1)
    s2 = e.expanding(min_periods=100).var().shift(1)
    return f + b, s2


def say(m: str) -> None:
    print(m, flush=True)


def _dm_regime(dloss: pd.Series, Sc: pd.Series):
    """Return (DM_calm, p_calm, n_calm, DM_stress, p_stress, n_stress)."""
    r = {}
    for lab, msk in (("calm", Sc == 0), ("stress", Sc == 1)):
        if msk.sum() >= 100:
            t, p = dm_vec(dloss[msk].to_numpy())
            r[f"DM_{lab}"], r[f"DM_{lab}_p"], r[f"n_{lab}"] = t, p, int(msk.sum())
    return r


# ---------------------------------------------------------------- main
def run(refresh: bool = False) -> None:
    panel, d, R = A.load_all()
    v, F, X = A.features(d, R)
    ok = pd.concat([v, X], axis=1).dropna().index
    y  = v.loc[ok]
    Z  = {"F": F.loc[ok], "X": X.loc[ok]}
    gk = np.exp(y)
    S  = R["S_l"].reindex(ok).ffill().fillna(0.0)

    P = pd.read_csv(TAB / "12d_forecasts.csv", index_col=0, parse_dates=True)

    # ---- STEP 1: generate or load lag-keyed NB cache ----------------------------
    lag_key = int(os.environ.get("STRESS_LAG", 0))
    LAG_CACHE = TAB / f"_cache_NB_lag{lag_key}.parquet"
    nb: dict[str, pd.Series] = {}
    if not refresh and LAG_CACHE.exists():
        say(f"=== loading NB from lag-keyed cache (lag={lag_key}) ===")
        NB = pd.read_parquet(LAG_CACHE)
        for col in NB.columns:
            nb[col] = NB[col]
    else:
        say(f"=== generating forecasts (lag={lag_key}) ===")
        for name, (kind, fs) in KINDS.items():
            f = A.walk_forward(y, Z[fs], kind, bias_corr=False)
            nb[name] = f
            say(f"  done {name}")
        # add GJR-GARCH from saved pipeline forecasts (already in log-variance space)
        if "GJR-GARCH" in P.columns:
            nb["GJR-GARCH"] = np.log(P["GJR-GARCH"].reindex(ok).replace(0, np.nan))
            say("  done GJR-GARCH (from 12d)")
        NB = pd.DataFrame(nb)
        NB.to_parquet(LAG_CACHE)
        say(f"  saved lag-keyed NB cache to {LAG_CACHE}")

    # rebuild DB and LV from NB every time (fast)
    db: dict[str, pd.Series] = {}
    lv: dict[str, pd.Series] = {}
    for name in NB.columns:
        fd, s2 = debias(NB[name], y)
        db[name] = fd
        lv[name] = np.exp(fd + 0.5 * s2.fillna(0.0))

    DB = pd.DataFrame(db)
    LV = pd.DataFrame(lv)
    all_models = list(NB.columns)

    # ---- reconcile audit forecasts against saved 12d -------------------
    say("=== reconcile vs 12d_forecasts.csv ===")
    rec_rows = []
    for name, (kind, fs) in KINDS.items():
        if name not in P.columns:
            continue
        f_bc     = A.walk_forward(y, Z[fs], kind, bias_corr=True)
        saved_log = np.log(P[name].reindex(f_bc.index).replace(0, np.nan))
        j = pd.concat([f_bc, saved_log], axis=1).dropna()
        diff = j.iloc[:, 0] - j.iloc[:, 1]
        rec_rows.append(dict(model=name, n=len(j),
                             corr=float(j.corr().iloc[0, 1]),
                             mean_diff=float(diff.mean()),
                             sd_diff=float(diff.std())))
    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(TAB / "12h_reconcile.csv", index=False)
    say(rec_df.to_string(index=False))

    # ---- common window ---------------------------------------------------
    pc = pd.DataFrame({m: np.log(P[m]) for m in KINDS if m in P.columns}).reindex(ok)
    if "GJR-GARCH" in P.columns:
        pc["GJR-GARCH"] = np.log(P["GJR-GARCH"].reindex(ok).replace(0, np.nan))
    common = (NB.dropna().index
              .intersection(DB.dropna().index)
              .intersection(LV.dropna().index)
              .intersection(pc.dropna().index))
    say(f"\nCommon window n={len(common)}  {common.min().date()} to {common.max().date()}")
    yc  = y.loc[common]
    gkc = gk.loc[common]
    Sc  = S.loc[common]
    n_stress, n_calm = int((Sc == 1).sum()), int((Sc == 0).sum())
    say(f"n_stress={n_stress}  n_calm={n_calm}")

    # ---- STEP 2 & 4: specs 1-5 ------------------------------------------
    say("\n=== three specs (+ QLIKE + level MSE) ===")
    bench = "HAR"
    alts  = [m for m in all_models if m != bench]

    specs_log = {
        "1_log_nobias":   NB.loc[common],
        "2_log_debiased": DB.loc[common],
        "3_pipeline_log": pc.loc[common],
    }

    rows = []
    for sp, Fm in specs_log.items():
        if bench not in Fm.columns:
            continue
        for a in alts:
            if a not in Fm.columns:
                continue
            # GJR-GARCH scale is not recalibrated for log-no-bias comparison
            if a == "GJR-GARCH" and sp == "1_log_nobias":
                rows.append(dict(spec=sp, model=a, notes="n/a - uncalibrated scale"))
                continue
            dloss = (yc - Fm[bench]) ** 2 - (yc - Fm[a]) ** 2   # STEP 2: correct form
            r = dict(spec=sp, model=a, n=len(common),
                     MSE_bench=float(np.mean((yc - Fm[bench]) ** 2)),
                     MSE_alt=float(np.mean((yc - Fm[a]) ** 2)))
            r["DM"], r["DM_p"] = dm_vec(dloss.to_numpy())
            r["CW"] = r["CW_p"] = float("nan")
            if a == "HAR-X":
                r["CW"], r["CW_p"] = A.cw(yc.to_numpy(),
                                           Fm[bench].to_numpy(),
                                           Fm[a].to_numpy())
            r.update(_dm_regime(dloss, Sc))
            rows.append(r)

    # spec 4: level QLIKE (debiased)
    for a in alts:
        if a not in LV.columns or bench not in LV.columns:
            continue
        q0, _  = qlike_masked(LV[bench].loc[common].to_numpy(), gkc.to_numpy())
        q1, n1 = qlike_masked(LV[a].loc[common].to_numpy(), gkc.to_numpy())
        dq = pd.Series(
            qvec(LV[bench].loc[common].to_numpy(), gkc.to_numpy()) -
            qvec(LV[a].loc[common].to_numpy(), gkc.to_numpy()),
            index=common)
        r = dict(spec="4_level_QLIKE_debiased", model=a, n=n1,
                 QLIKE_bench=q0, QLIKE_alt=q1)
        r["DM"], r["DM_p"] = dm_vec(dq.to_numpy())
        r["CW"] = r["CW_p"] = float("nan")
        r.update(_dm_regime(dq, Sc))
        rows.append(r)

    # spec 5: level MSE (debiased)
    for a in alts:
        if a not in LV.columns or bench not in LV.columns:
            continue
        dl5 = (LV[bench].loc[common] - gkc) ** 2 - (LV[a].loc[common] - gkc) ** 2
        r = dict(spec="5_level_MSE_debiased", model=a, n=len(common),
                 MSE_bench=float(np.mean((LV[bench].loc[common] - gkc) ** 2)),
                 MSE_alt=float(np.mean((LV[a].loc[common] - gkc) ** 2)))
        r["DM"], r["DM_p"] = dm_vec(dl5.to_numpy())
        r["CW"] = r["CW_p"] = float("nan")
        r.update(_dm_regime(dl5, Sc))
        rows.append(r)

    out12i = pd.DataFrame(rows)
    out12i.to_csv(TAB / "12i_three_specs.csv", index=False)
    pd.set_option("display.width", 260)
    say(out12i.round(4).to_string(index=False))

    # ---- STEP 3: HAR-X ablation with de-collinearised GFC cols ----------
    say("\n=== HAR-X ablation ===")
    macro_cols = [c for c in ("dVIX_l", "dUS10Y_l", "S_l") if c in X.columns]
    # GFC_l == GFC_neg_l + GFC_pos_l exactly; drop GFC_pos_l to remove collinearity
    GFC_COLS   = [c for c in X.columns if c.startswith("GFC") and c != "GFC_pos_l"]
    pipeline_X = [c for c in X.columns if c not in ("d", "w", "m")]

    ablation_sets = {
        "HAR+macro_only":           macro_cols,
        "HAR+recGFC_only":          GFC_COLS,
        "HAR+macro+recGFC":         macro_cols + GFC_COLS,
        "HAR+macro+recGFC_pipeline": pipeline_X,   # for assertion vs spec 2
    }

    arows = []
    bench_db = DB[bench].loc[common]

    for nm, extra in ablation_sets.items():
        if not extra:
            say(f"  {nm}: no columns - skipping")
            continue
        feat = pd.concat([F.loc[ok], X.loc[ok, extra]], axis=1)
        # rank check
        finite_rows = feat.dropna()
        rank = int(np.linalg.matrix_rank(
            np.column_stack([np.ones(len(finite_rows)), finite_rows.to_numpy()])))
        expected = finite_rows.shape[1] + 1
        say(f"  {nm}: rank={rank} expected={expected} {'OK' if rank == expected else 'RANK DEFICIENT'}")

        f_ab = A.walk_forward(y, feat, "OLS", bias_corr=False)
        fd_ab, _ = debias(f_ab, y)
        msk = fd_ab.reindex(common).notna()

        # STEP 2: correct loss form
        dl = (yc - bench_db) ** 2 - (yc - fd_ab.reindex(common)) ** 2
        dl_ok = dl[msk]
        t, p = dm_vec(dl_ok.to_numpy())
        ct, cp = A.cw(yc[msk].to_numpy(),
                      bench_db[msk].to_numpy(),
                      fd_ab.reindex(common)[msk].to_numpy())
        arows.append(dict(features=("HAR+macro+recGFC_pipeline (rank-deficient; same fit as full)"
                                    if nm == "HAR+macro+recGFC_pipeline" else nm),
                          extra_cols=";".join(extra),
                          n=int(msk.sum()), DM=t, DM_p=p, CW=ct, CW_p=cp))

    out12j = pd.DataFrame(arows)
    out12j.to_csv(TAB / "12j_harx_ablation.csv", index=False)
    say(out12j.round(4).to_string(index=False))

    # STEP 2 assertion: pipeline row must match spec 2 HAR-X exactly
    full_rows = out12j[out12j.features.str.startswith("HAR+macro+recGFC_pipeline")]
    spec2_row = out12i[(out12i.spec == "2_log_debiased") & (out12i.model == "HAR-X")]
    if len(full_rows) and len(spec2_row):
        dm_diff = abs(float(full_rows.iloc[0]["DM"]) - float(spec2_row.iloc[0]["DM"]))
        cw_diff = abs(float(full_rows.iloc[0]["CW"]) - float(spec2_row.iloc[0]["CW"]))
        say(f"\nAssertion: DM diff={dm_diff:.4f}  CW diff={cw_diff:.4f}")
        assert dm_diff < 0.01 and cw_diff < 0.01, (
            f"ablation pipeline row != spec 2: DM diff={dm_diff:.4f} CW diff={cw_diff:.4f}")
        say("Assertion PASSED")
    else:
        say("WARNING: could not run assertion (rows missing)")

    say("\n=== DONE ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="Recompute walk_forward even if cache exists")
    args = ap.parse_args()
    try:
        run(refresh=args.refresh)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
