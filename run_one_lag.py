"""Run audit_v3 at a single STRESS_LAG, then copy 12i/12j to lag-specific files.
Usage: python run_one_lag.py <lag>
"""
import os, sys, shutil, importlib
from pathlib import Path

lag = int(sys.argv[1])
os.environ["STRESS_LAG"] = str(lag)

# Remove ALL lag-keyed caches (including unkeyed legacy) so walk_forward runs clean
for _c in list(Path("outputs/tables").glob("_cache_NB_lag*.parquet")):
    _c.unlink(); print(f"deleted {_c.name}", flush=True)
_old = Path("outputs/tables/_cache_NB.parquet")
if _old.exists():
    _old.unlink(); print("deleted legacy _cache_NB.parquet", flush=True)

# Force reload in correct order
sys.path.insert(0, str(Path(__file__).parent))
import rconfig, models, audit_v2, audit_v3
importlib.reload(rconfig)
importlib.reload(models)
importlib.reload(audit_v2)
importlib.reload(audit_v3)

print(f"=== STRESS_LAG={lag} C.STRESS_LAG={rconfig.STRESS_LAG} ===", flush=True)
audit_v3.run(refresh=True)

# Copy outputs
TAB = Path("outputs/tables")
for src, dst in ((TAB/"12i_three_specs.csv", TAB/f"12i_lag{lag}.csv"),
                 (TAB/"12j_harx_ablation.csv", TAB/f"12j_lag{lag}.csv"),
                 (TAB/"12h_reconcile.csv", TAB/f"12h_lag{lag}.csv")):
    if src.exists():
        shutil.copy2(src, dst)
        print(f"saved {dst.name}", flush=True)

# Clean cache for next run
if CACHE.exists():
    CACHE.unlink()
print(f"=== lag={lag} DONE ===", flush=True)
