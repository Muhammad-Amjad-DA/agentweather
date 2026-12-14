import pandas as pd
import streamlit as st

st.set_page_config(page_title="AgentWeather Karachi", layout="wide")

LABELS = {"temperature": ("Temperature", "°C"), "humidity": ("Humidity", "%"),
          "precipitation": ("Rain", "mm"), "precipitation_probability": ("Rain chance", "%"),
          "wind_speed": ("Wind speed", "km/h"), "wind_direction": ("Wind direction", "°"),
          "uv_index": ("UV index", ""), "us_aqi": ("AQI (US EPA)", "")}


@st.cache_resource
def connect():
    import hopsworks
    project = hopsworks.login(project="Agent_Weather_project", host="eu-west.cloud.hopsworks.ai",
                              port=443, api_key_value=st.secrets["HOPSWORKS_KEY"])
    return project.get_feature_store()


@st.cache_data(ttl=900)
def load(name, version=1):
    try:
        d = connect().get_feature_group(name, version=version).read()
    except Exception:
        return pd.DataFrame()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]) and d[c].dt.tz is not None:
            d[c] = d[c].dt.tz_localize(None)
    return d


raw = load("weather_raw")
ledger = load("forecast_ledger")
reports = load("weather_reports")
alerts = load("alert_log")
drift = load("drift_log")
calls = load("agent_call_log")
shap = load("model_explanations", 2)

st.title("AgentWeather: Karachi 24-hour forecast")
if raw.empty or ledger.empty:
    st.warning("No data yet. The hourly pipeline fills this page.")
    st.stop()

latest_run = ledger[ledger["run_time"] == ledger["run_time"].max()].set_index("metric")
target = latest_run["target_time"].iloc[0]
st.caption(f"Last update {ledger['run_time'].max():%d %b %Y, %I:%M %p} (Karachi time). "
           f"Forecast for {target:%d %b %Y, %I %p}. Runs every hour on GitHub Actions.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Forecast", "Agent activity", "Drift and LLM calls",
                                        "EDA", "Model explanations"])

with tab1:
    cols = st.columns(4)
    for i, (m, (name, unit)) in enumerate(LABELS.items()):
        if m in latest_run.index:
            r = latest_run.loc[m]
            cols[i % 4].metric(f"{name} in 24h", f"{r['forecast']:g} {unit}",
                               f"{r['forecast'] - r['current_value']:+.1f} vs now",
                               help=f"Model: {r['model']} v{r['model_version']}")

    st.subheader("Weather report")
    if reports.empty:
        st.info("No report yet.")
    else:
        rep = reports.sort_values("run_time").iloc[-1]
        st.write(rep["report"])
        st.caption(f"Written {rep['run_time']:%d %b, %I:%M %p} by {'the LLM' if rep['source'] == 'llm' else 'the fallback template'} "
                   f"({rep['trigger']}).")

    st.subheader("Last 7 days and the 24h forecast")
    pick = st.selectbox("Metric", list(LABELS), format_func=lambda m: LABELS[m][0])
    hist = raw[raw["time"] > raw["time"].max() - pd.Timedelta(days=7)].set_index("time")[[pick]]
    hist.columns = ["Observed"]
    fc = ledger[ledger["metric"] == pick].set_index("target_time")[["forecast"]]
    fc = fc[fc.index > raw["time"].max() - pd.Timedelta(days=7)]
    fc.columns = ["Forecast (made 24h earlier)"]
    st.line_chart(hist.join(fc, how="outer"))

with tab2:
    st.subheader("Alerts (last 24 hours)")
    recent = alerts[alerts["run_time"] > alerts["run_time"].max() - pd.Timedelta(hours=24)] if not alerts.empty else alerts
    if recent.empty:
        st.success("No hazard alerts in the last 24 hours.")
    else:
        for _, a in recent.sort_values("run_time", ascending=False).drop_duplicates(["metric", "level"]).iterrows():
            with st.container(border=True):
                st.markdown(f"**{a['hazard']}** · {a['metric']} forecast {a['value']:g} (threshold {a['threshold']:g})")
                st.write("**General public:**", a["general_public"])
                st.write("**Sensitive groups:**", a["sensitive_groups"])
                st.write("**Outdoor workers:**", a["outdoor_workers"])
    st.subheader("All alerts")
    if not alerts.empty:
        st.dataframe(alerts.sort_values("run_time", ascending=False)[
            ["run_time", "metric", "level", "hazard", "value", "threshold", "text_source"]], hide_index=True)

with tab3:
    st.subheader("Drift checks (latest run)")
    if drift.empty:
        st.info("No drift checks yet.")
    else:
        last = drift[drift["run_time"] == drift["run_time"].max()]
        st.dataframe(last[["metric", "drift_type", "score", "threshold", "drifted", "action"]], hide_index=True)
        st.subheader("Drift events over time")
        events = drift[drift["drifted"]]
        st.bar_chart(events.groupby([events["run_time"].dt.date, "metric"]).size().unstack(fill_value=0))

    st.subheader("LLM calls")
    if calls.empty:
        st.info("No LLM calls yet.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total calls", len(calls))
        c2.metric("Failed calls", int((calls["status"] == "failed").sum()))
        c3.metric("Median latency", f"{calls['latency_ms'].median():.0f} ms")
        failed = calls[calls["status"] == "failed"]
        st.markdown("**Failure log**")
        if failed.empty:
            st.success("No failed LLM calls.")
        else:
            st.dataframe(failed.sort_values("time", ascending=False)[["time", "agent", "model", "error"]], hide_index=True)

with tab4:
    metrics = list(LABELS)
    st.subheader("Average by hour of day")
    raw["hour"] = raw["time"].dt.hour
    pick2 = st.selectbox("Metric ", metrics, format_func=lambda m: LABELS[m][0])
    st.line_chart(raw.groupby("hour")[pick2].mean())
    st.subheader("Daily average over time")
    st.line_chart(raw.set_index("time")[pick2].resample("D").mean())
    st.subheader("Average by month")
    st.bar_chart(raw.groupby(raw["time"].dt.month)[pick2].mean())
    st.subheader("How often the air is unhealthy")
    cats = pd.cut(raw["us_aqi"], [0, 50, 100, 150, 200, 300, 500],
                  labels=["Good", "Moderate", "Unhealthy (sensitive)", "Unhealthy", "Very unhealthy", "Hazardous"],
                  include_lowest=True)
    st.bar_chart(cats.value_counts(normalize=True).mul(100).round(1))

with tab5:
    if shap.empty:
        st.info("No explanations saved yet.")
    else:
        st.caption("Top features behind each model's 24h forecast (SHAP for Ridge and RandomForest, "
                   "permutation importance for LSTM). Metrics without a row use the 24h baseline.")
        for m in shap["metric"].unique():
            s = shap[shap["metric"] == m].sort_values("importance", ascending=False)
            st.markdown(f"**{LABELS.get(m, (m, ''))[0]}** · {s['model'].iloc[0]} v{s['version'].iloc[0]} · {s['method'].iloc[0]}")
            st.bar_chart(s.set_index("feature")["importance"], horizontal=True)
