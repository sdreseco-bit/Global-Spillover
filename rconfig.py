from pathlib import Path
import os, datetime
PROC = Path("data/processed"); OUT = Path("outputs")
TAB = OUT / "tables"; FIG = OUT / "figures"
for _p in (TAB, FIG): _p.mkdir(parents=True, exist_ok=True)

INDIA = "NIFTY"
GLOBAL_EQ = ["SPY", "VGK", "EWJ", "EWZ", "EWY", "EWT", "FXI", "EZA"]   # non-India global block for the factor
DCC_SET = ["NIFTY", "SPY", "EEM", "EWZ", "EZA", "FXI"]
CONNECT_SET = ["NIFTY", "SPY", "VGK", "EWJ", "EEM", "EWZ", "EZA", "FXI"]
LAG_US_FOR_CONNECT = ["SPY", "VGK"]          # US/Europe close after Asia: lag one day
HEDGE_INSTR = "EEM"
BREAK_DATES = {"GFC_Lehman": "2008-09-15", "Taper_Tantrum": "2013-05-22",
               "COVID": "2020-03-11", "Fed_Hike_2022": "2022-03-16"}
SUBPERIODS = {"2007-09_to_2012": ("2005-01-01", "2012-12-31"), "2013-2019": ("2013-01-01", "2019-12-31"),
              "2020-2021": ("2020-01-01", "2021-12-31"), "2022-": ("2022-01-01", "2026-12-31")}
EVENTS = {
    "GFC_2008-09":      ("2008-01-01", "2009-06-30"),
    "taper_2013":       ("2013-01-01", "2014-03-31"),
    "COVID_2020":       ("2020-01-01", "2020-12-31"),
    "tightening_2022":  ("2022-01-01", "2023-06-30"),
}
TRIM = 0.15; MAX_BREAKS = 5
MC_REPS = 99          # Monte Carlo reps for Perron critical values (raise to 499+ for the paper)
BOOT_REPS = 199       # wild-bootstrap reps for sup-F p-values
HAC_LAGS = 5
VAR_MAXLAG = 5; FEVD_H = 10; ROLL_WIN = 252; ROLL_STEP = 5
MIN_TRAIN = 1000; REFIT_EVERY = 100
VAR_ALPHAS = (0.01, 0.05)
STRESS_SHOCK_PP = 1.5   # US 10y shock (percentage points) for the stress scenario
SEED = 42

# STLFSI4 release lag (business days beyond the standard shift(1) already applied to all regressors).
# STLFSI4 observation date = Friday; released the following Wednesday (~4 business days later).
# STRESS_LAG=5 ensures the value used on any day is at least 6 business days old.
# See docs/STRESS_FLAG_TIMING.md.
STRESS_LAG = int(os.environ.get("STRESS_LAG", 3))

RUN_DATE = datetime.date.today().isoformat()
