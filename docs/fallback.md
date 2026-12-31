# Fallback storage: decisions and reasoning

## What happened
- On 31 December 2026 the Hopsworks free plan reached its $10 monthly budget and the project was frozen
- Without a fallback, the hourly forecasts, alerts, drift checks and the dashboard all stop until the budget resets

## Goal
- Keep data collection, inference and the 4 agents running while Hopsworks is unavailable
- Switch back to Hopsworks by itself when it returns, and copy over everything saved during the outage
- Keep the fallback in place permanently, not just for this outage

## Choice of backup storage: a `data` branch in this GitHub repository

| Option | Why it was or was not chosen |
|---|---|
| **`data` branch in this repo (chosen)** | Free, no new account or key, GitHub Actions can already write to it with its built-in token, the dashboard can read it from a public URL, and it sits next to the code it belongs to |
| Committing files to `main` | Rejected: hourly commits would flood the code history |
| GitHub Actions artifacts | Rejected: deleted after 90 days and not readable by the dashboard without a token |
| Supabase / Neon (Postgres) | Rejected for now: needs another account and key, and has its own free limits |
| Hugging Face datasets, Google Drive | Rejected: extra token and extra library for no real benefit here |

- The `data` branch is rewritten as a single commit on every run, so its history does not grow
- Tables are stored as Parquet files (about 1–3 MB in total), models as the same files the Model Registry uses, plus `status.json`

## How it works
1. **Every run writes to the backup**, whether Hopsworks works or not. The backup is always complete
2. **At the start of each run** the pipeline logs in to Hopsworks and makes one small test read, with time limits (3 min login, 5 min read, 25 min insert)
3. **Hopsworks works:** read from and write to Hopsworks (as before) and also to the backup
4. **Hopsworks fails or times out:** the run switches to the backup for reading and writing. `status.json` records `active_source: backup` and opens an outage with its start time and reason
5. **Models:** loaded from the Model Registry when it works (and copied to the backup each time); otherwise from `models/` in the backup. Nightly training saves new models to both
6. **Hopsworks returns:** the first run that can log in copies every row that Hopsworks is missing from the backup to Hopsworks, closes the outage in `status.json` and switches back to `hopsworks`
7. **Dashboard:** reads `status.json`, shows the active data source and the last update time, and reads the tables from Hopsworks or from the backup to match

## Missed hours and backtests
- Missed weather hours are filled from the Open-Meteo historical API, so the weather data has no gaps
- Forecasts for hours with no live run (outage, or GitHub skipping a scheduled run) are made later and saved separately in `backtest_ledger` with `run_type = backtest` and the time they were created
- Live forecasts in `forecast_ledger` are never changed, so test results from before the outage stay exactly as they were

## Trade-offs and limits
- Hopsworks stays the main store when it works. The backup doubles the writes, but they are small
- Two workflows writing at once could overwrite each other's backup, so the hourly, training and export workflows share one concurrency group and never run together
- Log tables saved in Hopsworks before the backup existed are exported once with the `Export backup` workflow if Hopsworks can be read; if it cannot, weather data is rebuilt from Open-Meteo and the old logs stay in Hopsworks until it returns
