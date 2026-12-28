# AgentWeather

Automated 24-hour weather and air-quality forecasting for Karachi with an agentic layer, built for the 10Pearls SHINE Internship (Cohort 10).

**Live dashboard:** https://agentweather-khi-forecast.streamlit.app/

**Project report (PDF):** [AgentWeather_Report.pdf](AgentWeather_Report.pdf)

![AgentWeather dashboard](images/dashboard.png)

## What it does
Every hour the system fetches Karachi's weather and air quality, forecasts the next 24 hours, raises hazard alerts, checks for drift and writes a news-style weather report. Models are retrained every night and replaced only when a new model is better.

## Metrics forecast (24 hours ahead)
Temperature, humidity, precipitation (mm and probability), wind (speed and direction), UV index, US AQI.

## Data sources
| Source | Used for |
|---|---|
| OpenWeather (free tier) | Live temperature, humidity, wind, precipitation, PM2.5, PM10 |
| Open-Meteo (free, no key) | Live UV index, rain probability, US AQI; historical backfill from Jan 2025; filling missed hours |
| AQICN | Tested; the only Karachi station has not reported since March 2025, so it is not used |

All data is for Karachi (24.86°N, 67.01°E). AQI is on the US EPA scale (0–500).

## How it works
1. **Feature pipeline (hourly):** fetches the current hour, fuses the sources into one record, fills gaps (time interpolation up to 6 hours, then last known value), adds time features, 1-hour change and 24-hour averages, and stores raw data and features in the Hopsworks Feature Store.
2. **Agents (hourly, LangGraph):**
   - **Forecast Agent:** loads the latest features and the current model for each metric and forecasts 24 hours ahead.
   - **Alert Agent:** fixed rules check all metrics for hazards; Groq writes messages for the general public, sensitive groups and outdoor workers, with a template fallback.
   - **Drift Agent:** data drift (PSI, last 7 days vs the same weeks last year) and model drift (recent forecast error vs validation error); requests retraining when drift crosses the threshold, at most once a day.
   - **Weather Report Agent:** writes a news-style report once a day and after a new alert, with a template fallback.
3. **Training (daily and on drift):** trains Ridge, RandomForest, Prophet and LSTM on a time-based 80/20 split and compares each with a 24-hour persistence baseline using RMSE, MAE and R². A model is used only if it beats the baseline on all three; it replaces the current model only if it scores better on the same validation data.
4. **Dashboard (Streamlit):** forecasts, report, alerts, drift, LLM calls, EDA and SHAP explanations.

## Logging (Hopsworks Feature Store)
| Table | Contents |
|---|---|
| `forecast_ledger` | Every forecast: run time, metric, model, forecast |
| `alert_log` | Every alert with the three audience messages |
| `weather_reports` | Every report and whether the LLM or the fallback wrote it |
| `agent_call_log` | Every LLM call: prompt, response, latency, status (failed calls = failure log) |
| `drift_log` | Every drift check: metric, type, score, threshold, action |
| `model_explanations` | Top features per model (SHAP / permutation importance) |

## Automation (GitHub Actions)
| Workflow | Schedule | Runs |
|---|---|---|
| Hourly pipeline | Every hour | `feature_pipeline.py`, then `agents.py` |
| Daily training | 2:23 AM Karachi time, and when the Drift Agent requests it | `training_pipeline.py` |

## Repository structure
| Path | Purpose |
|---|---|
| `pipelines/` | Scripts run by GitHub Actions |
| `.github/workflows/` | Hourly and daily schedules |
| `app/` | Streamlit dashboard |
| `notebooks/` and root notebooks | Backfill, live fetch, EDA, training with SHAP, agents with tests |

## How to run it yourself
1. Create free accounts and keys: OpenWeather, Hopsworks (project and API key), Groq.
2. Fork this repository and add the keys under **Settings → Secrets and variables → Actions**: `OPENWEATHER_KEY`, `HOPSWORKS_KEY`, `GROQ_API_KEY`.
3. Run the Backfill and Training notebooks once (in Colab, with the same keys in Colab Secrets) to create the tables and first models.
4. Enable the workflows in the **Actions** tab.
5. Deploy `app/dashboard.py` on Streamlit Community Cloud with `HOPSWORKS_KEY` in its Secrets.

No keys are stored in this repository.

## Limitations
- AQI comes from the Open-Meteo/CAMS model rather than a ground station, so very local pollution spikes may be smoothed.
- Rain is rare in Karachi and wind direction is circular, so the 24-hour baseline is hard to beat for those metrics.
- GitHub may delay scheduled runs by several minutes at busy times.
