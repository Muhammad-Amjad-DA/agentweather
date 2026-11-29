# AgentWeather

Agentic 24-hour weather and air-quality forecasting for Karachi, built for the 10Pearls SHINE Internship (Cohort 10).

## Metrics forecast (24 hours ahead)
Temperature, humidity, precipitation (mm and probability), wind (speed and direction), UV index, US AQI.

## Data sources
| Source | Used for |
|---|---|
| OpenWeather (free tier) | Live temperature, humidity, wind, precipitation, PM2.5, PM10 |
| Open-Meteo (free, no key) | Live UV index, rain probability, US AQI; historical backfill from Jan 2025 |
| AQICN | Tested; the only Karachi station has not reported since March 2025, so it is not used |

## Pipeline
1. **Backfill**: hourly history from Jan 2025, fused on timestamp, validated (range checks, no duplicate or missing hours), stored in the Hopsworks Feature Store (`weather_raw`, `weather_features`).
2. **Feature pipeline**: live fetch from OpenWeather and Open-Meteo, fused into one hourly record.
3. **Training**: 24h targets, 80/20 time-based split, compared against a 24h persistence baseline. Models: Ridge, RandomForest, Prophet, LSTM.
4. **Model selection**: a model is accepted only if it beats the baseline on RMSE, MAE and R². Otherwise the baseline is kept. Selected models are stored in the Hopsworks Model Registry and replaced only when a new model scores better.

