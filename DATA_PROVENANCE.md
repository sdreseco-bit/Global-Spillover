# Data Provenance

Generated from `data/processed/data_quality_log.csv`.

## Series sources

| Series | Source | First obs | Last obs | N | Missing share |
|---|---|---|---|---|---|
| US10Y | FRED (fredgraph.csv) | 2005-01-03 | 2026-12-09 | 5488 | 0.0 |
| US2Y | FRED (fredgraph.csv) | 2005-01-03 | 2026-12-09 | 5488 | 0.0 |
| FEDFUNDS | FRED (fredgraph.csv) | 2005-01-01 | 2026-12-09 | 8013 | 0.0 |
| SPREAD_10Y2Y | FRED (fredgraph.csv) | 2005-01-03 | 2026-12-10 | 5489 | 0.0 |
| VIX | FRED (fredgraph.csv) | 2005-01-03 | 2026-12-10 | 5554 | 0.0 |
| SP500 | FRED (fredgraph.csv) | 2016-12-12 | 2026-12-10 | 2513 | 0.0 |
| USD_BROAD | FRED (fredgraph.csv) | 2006-01-02 | 2026-12-04 | 5245 | 0.0 |
| USDINR | FRED (fredgraph.csv) | 2005-01-03 | 2026-12-04 | 5492 | 0.0 |
| STLFSI4 | FRED (fredgraph.csv) | 2005-01-07 | 2026-12-04 | 1144 | 0.0 |
| BRENT | FRED (fredgraph.csv) | 2005-01-04 | 2026-12-08 | 5490 | 0.0 |
| WTI | FRED (fredgraph.csv) | 2005-01-03 | 2026-12-08 | 5375 | 0.0 |
| INDIA10Y_M | FRED (fredgraph.csv) | 2011-12-01 | 2026-10-01 | 179 | 0.0 |
| INDIA_CPI_M | FRED (fredgraph.csv) | 2005-01-01 | 2025-03-01 | 243 | 0.0 |
| INDIA_IP_M | FRED (fredgraph.csv) | 2005-01-01 | 2023-01-01 | 217 | 0.0 |
| INDIA_RATE_M | FRED (fredgraph.csv) | 2005-01-01 | 2022-07-01 | 211 | 0.0 |
| US_CPI_M | FRED (fredgraph.csv) | 2005-01-01 | 2026-11-01 | 262 | 0.0 |
| US_IP_M | FRED (fredgraph.csv) | 2005-01-01 | 2026-10-01 | 262 | 0.0 |
| TERM_PREM | FRED (fredgraph.csv) | 2005-01-03 | 2026-12-04 | 5485 | 0.0 |
| SPY | Yahoo (fallback) | 2005-01-03 | 2026-12-10 | 5520 | 0.0 |
| QQQ | Yahoo (fallback) | 2005-01-03 | 2026-12-10 | 5520 | 0.0 |
| VGK | Yahoo (fallback) | 2005-03-10 | 2026-12-10 | 5474 | 0.0 |
| EWJ | Yahoo (fallback) | 2005-01-03 | 2026-12-10 | 5520 | 0.0 |
| EEM | Yahoo (fallback) | 2005-01-03 | 2026-12-10 | 5520 | 0.0 |
| EWZ | Yahoo (fallback) | 2005-01-03 | 2026-12-10 | 5520 | 0.0 |
| EWY | Yahoo (fallback) | 2005-01-03 | 2026-12-10 | 5520 | 0.0 |
| EWT | Yahoo (fallback) | 2005-01-03 | 2026-12-10 | 5520 | 0.0 |
| FXI | Yahoo (fallback) | 2005-01-03 | 2026-12-10 | 5520 | 0.0 |
| EZA | Yahoo (fallback) | 2005-01-03 | 2026-12-10 | 5520 | 0.0 |
| INDA | Yahoo (fallback) | 2012-02-03 | 2026-12-10 | 3735 | 0.0 |
| GLD | Yahoo (fallback) | 2005-01-03 | 2026-12-10 | 5520 | 0.0 |
| USO | Yahoo (fallback) | 2006-04-10 | 2026-12-10 | 5201 | 0.0 |
| NIFTY | Yahoo | 2007-09-17 | 2026-12-10 | 4718 | 0.0 |
| SENSEX | Yahoo | 2005-01-03 | 2026-12-10 | 5393 | 0.0 |
| INDIAVIX | Yahoo | 2008-03-03 | 2026-12-10 | 4599 | 0.0 |
| DXY | Yahoo | 2005-01-03 | 2026-12-10 | 5526 | 0.0 |
| EURUSD | Yahoo | 2005-01-03 | 2026-12-10 | 5691 | 0.0 |
| JPYUSD | Yahoo | 2005-01-03 | 2026-12-10 | 5691 | 0.0 |
| BTC | Yahoo (crypto fallback) | 2014-09-17 | 2026-12-10 | 4468 | 0.0 |
| ETH | Yahoo (crypto fallback) | 2017-11-09 | 2026-12-10 | 3319 | 0.0 |

## Notes

- **FRED keyless access:** All FRED series fetched via the public `fredgraph.csv` endpoint (no API key required). This returns the same data as the FRED API.
- **Alpha Vantage:** No `AV_API_KEY` was set during the recorded runs; all price series defaulted to Yahoo Finance. The AV-vs-Yahoo cross-check (`data/processed/av_yahoo_crosscheck.csv`) requires `AV_API_KEY` to be set before it can be populated.
- **PENDING — AV cross-check:** `docs/AV_VS_YAHOO_PENDING.md` — no AV key present. Set `AV_API_KEY` in `.env` and re-run `python build_panel.py` to populate `data/processed/av_yahoo_crosscheck.csv`.
- **GOLD_FRED:** FRED series `GOLDAMGBD228NLBM` returned HTTP 404 (discontinued). Gold coverage is from the GLD ETF (Yahoo).
- **India 10Y daily:** Yahoo `^INBMK10Y` returns HTTP 404. The India 10Y monthly anchor is FRED `INDIRLTLT01STM` (`INDIA10Y_M`), forward-filled ≤70 business days.
- **NIFTY start date:** Yahoo daily history begins 2007-09-17. The 2005–2007 window has no NIFTY observations by construction.
