"""run_pipeline_one_lag.py <lag>
Run the pipeline steps that depend on STRESS_LAG (05, 06, 08, 12, 13),
then run audit_v3 --refresh, then copy every lag-sensitive table to
outputs/tables/lag<N>/ for use in the sensitivity comparison.
Usage: python run_pipeline_one_lag.py 3
"""
import os, sys, shutil, importlib, subprocess
from pathlib import Path

lag = int(sys.argv[1])
os.environ["STRESS_LAG"] = str(lag)

# Remove all lag-keyed NB caches
for c in Path("outputs/tables").glob("_cache_NB_lag*.parquet"):
    c.unlink(); print(f"deleted {c.name}", flush=True)
c0 = Path("outputs/tables/_cache_NB.parquet")
if c0.exists(): c0.unlink(); print("deleted _cache_NB.parquet", flush=True)

print(f"\n=== PIPELINE lag={lag} ===", flush=True)
# Steps that depend on STRESS_LAG via S_l
steps = "05_mean_variance_equations,06_garch_arx_markov,08_local_projections,12_forecasting,13_risk_hedging"
run = sys.executable
result = subprocess.run(
    [run, "perplexity codes/global_spillovers_research_code/src/run_all.py",
     "--only", steps],
    env={**os.environ},
    capture_output=False
)
if result.returncode != 0:
    print(f"Pipeline FAILED for lag={lag}", flush=True)
    sys.exit(1)

# Run audit_v3 --refresh for the forecast comparison
sys.path.insert(0, str(Path(__file__).parent))
import rconfig, models, audit_v2, audit_v3
importlib.reload(rconfig); importlib.reload(models)
importlib.reload(audit_v2); importlib.reload(audit_v3)
print(f"\n=== AUDIT_V3 lag={lag} ===", flush=True)
audit_v3.run(refresh=True)

# Copy all lag-sensitive tables to outputs/tables/lag{N}/
TAB = Path("outputs/tables")
dest = TAB / f"lag{lag}"
dest.mkdir(exist_ok=True)
save_files = [
    "05a_mean_equation.csv", "05a_mean_wald.csv",
    "05d_variance_equation.csv", "05d_variance_wald.csv",
    "06a_gjr_garch_arx.csv",
    "08a_local_projections.csv", "08b_stress_scenario_UST10Y.csv",
    "12i_three_specs.csv", "12j_harx_ablation.csv", "12h_reconcile.csv",
    "13a_var_backtest.csv", "13b_hedging.csv",
]
for fn in save_files:
    src = TAB / fn
    if src.exists():
        shutil.copy2(src, dest / fn)
        print(f"  saved {fn}", flush=True)
# Also save with lag suffix in the main tables folder for direct reference
for fn in ["12i_three_specs.csv", "12j_harx_ablation.csv", "12h_reconcile.csv"]:
    src = TAB / fn
    if src.exists():
        shutil.copy2(src, TAB / fn.replace(".csv", f"_lag{lag}.csv"))

# Clean cache
for c in Path("outputs/tables").glob("_cache_NB_lag*.parquet"):
    c.unlink()
print(f"\n=== lag={lag} DONE ===", flush=True)
