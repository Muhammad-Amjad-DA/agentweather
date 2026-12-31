import io
import requests
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="AgentWeather Karachi", page_icon="🌤️", layout="wide")

METRICS = {
    "temperature": ("Temperature", "°C"),
    "humidity": ("Humidity", "%"),
    "wind_speed": ("Wind speed", "km/h"),
    "wind_direction": ("Wind direction", "°"),
    "precipitation": ("Rain", "mm"),
    "precipitation_probability": ("Rain chance", "%"),
    "uv_index": ("UV index", ""),
    "us_aqi": ("AQI (US EPA)", ""),
}
BLUE = "#338ced"
ORANGE = "#e76624"
GREY = "#9c9c9c"
BACKUP_URL = "https://raw.githubusercontent.com/Muhammad-Amjad-DA/agentweather/data/"


def name(metric):
    return METRICS[metric][0]


def aqi_category(aqi):
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Moderate"
    if aqi <= 150:
        return "Unhealthy for sensitive groups"
    if aqi <= 200:
        return "Unhealthy"
    if aqi <= 300:
        return "Very unhealthy"
    return "Hazardous"


@st.cache_resource
def connect():
    import hopsworks
    project = hopsworks.login(project="Agent_Weather_project", host="eu-west.cloud.hopsworks.ai",
                              port=443, api_key_value=st.secrets["HOPSWORKS_KEY"])
    return project.get_feature_store()


def fix_times(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]) and df[col].dt.tz is not None:
            df[col] = df[col].dt.tz_localize(None)
    return df


@st.cache_data(ttl=300)
def load_status():
    try:
        return requests.get(BACKUP_URL + "status.json", timeout=20).json()
    except Exception:
        return {}


@st.cache_data(ttl=900)
def load_backup(table):
    try:
        r = requests.get(BACKUP_URL + table + ".parquet", timeout=60)
        r.raise_for_status()
        return fix_times(pd.read_parquet(io.BytesIO(r.content)))
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=900)
def load(table, version=1):
    if load_status().get("active_source", "hopsworks") == "hopsworks":
        try:
            return fix_times(connect().get_feature_group(table, version=version).read())
        except Exception:
            pass
    return load_backup(table)


status = load_status()
source = status.get("active_source", "hopsworks")
source_name = "Hopsworks Feature Store" if source == "hopsworks" else "Backup storage (GitHub data branch)"


weather = load("weather_raw")
forecasts = load("forecast_ledger")
reports = load("weather_reports")
alerts = load("alert_log")
drift = load("drift_log")
llm_calls = load("agent_call_log")
explanations = load("model_explanations", 2)
backtests = load_backup("backtest_ledger")

st.title("🌤️ AgentWeather: Karachi 24-hour forecast")

if weather.empty or forecasts.empty:
    st.warning("No data yet. The hourly pipeline fills this page.")
    st.stop()

weather = weather.sort_values("time")
last_run = forecasts["run_time"].max()
latest = forecasts[forecasts["run_time"] == last_run].set_index("metric")
target_time = latest["target_time"].iloc[0]

with st.sidebar:
    st.header("System status")
    st.write(f"**Data source:** {source_name}")
    st.write(f"**Last updated:** {status.get('last_updated', 'unknown')[:16]}")
    st.write(f"**Latest weather data:** {weather['time'].max():%d %b, %I %p}")
    st.write(f"**Latest forecast run:** {last_run:%d %b, %I:%M %p}")
    st.write(f"**Hours of data stored:** {len(weather):,}")
    if st.button("🔄 Refresh data"):
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.write("**How it works**")
    st.write("Every hour, GitHub Actions fetches new weather data, saves it to Hopsworks "
             "and to a backup copy on GitHub, and runs 4 agents: Forecast, Alert, Drift and Weather Report. "
             "The models are retrained every night. If Hopsworks is down, everything runs on the backup.")
    outages = status.get("outages", [])
    if outages:
        st.write("**Hopsworks outages**")
        for o in outages:
            st.caption(f"{o['start'][:16]} → {(o['end'] or 'ongoing')[:16]}: {o.get('reason', '')}")
    st.caption("All times are Karachi time. AQI uses the US EPA scale.")

st.caption(f"Forecast made on {last_run:%d %b %Y at %I:%M %p} for **{target_time:%A %d %b, %I %p}**. "
           f"Last updated {status.get('last_updated', 'unknown')[:16]} · Data source: **{source_name}**")
if source == "backup":
    st.warning("Hopsworks is unavailable, so the system is running on its backup storage. "
               "Forecasts and agents keep running; data is copied back to Hopsworks when it returns.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Forecast", "🚨 Alerts", "🧭 Drift & LLM calls", "🔍 EDA", "🧠 Models"])

with tab1:
    st.subheader("Forecast for the next 24 hours")
    cols = st.columns(4)
    for i, metric in enumerate(METRICS):
        if metric not in latest.index:
            continue
        row = latest.loc[metric]
        label, unit = METRICS[metric]
        change = row["forecast"] - row["current_value"]
        cols[i % 4].metric(f"{label}", f"{row['forecast']:.1f} {unit}", f"{change:+.1f} from now", border=True,
                           help=f"Now: {row['current_value']:.1f} {unit}. Model: {row['model']} (version {row['model_version']})")
    aqi = latest.loc["us_aqi", "forecast"]
    st.info(f"Air quality in 24 hours: **{aqi_category(aqi)}** (AQI {aqi:.0f})")

    st.subheader("Weather report")
    if reports.empty:
        st.write("No report yet.")
    else:
        report = reports.sort_values("run_time").iloc[-1]
        st.write(report["report"])
        writer = "the LLM (Groq)" if report["source"] == "llm" else "the backup template"
        st.caption(f"Written on {report['run_time']:%d %b at %I:%M %p} by {writer}. Reason: {report['trigger']}.")

    st.subheader("Past values and forecasts")
    c1, c2 = st.columns(2)
    metric = c1.selectbox("Metric", list(METRICS), format_func=name)
    days = c2.slider("Days to show", 1, 30, 7)
    start = weather["time"].max() - pd.Timedelta(days=days)
    observed = weather[weather["time"] > start][["time", metric]].rename(columns={metric: "value"})
    observed["series"] = "Observed"
    predicted = forecasts[(forecasts["metric"] == metric) & (forecasts["target_time"] > start)]
    predicted = predicted[["target_time", "forecast"]].rename(columns={"target_time": "time", "forecast": "value"})
    predicted["series"] = "Forecast"
    parts = [observed, predicted]
    if len(backtests):
        bt = backtests[(backtests["metric"] == metric) & (backtests["target_time"] > start)]
        bt = bt[["target_time", "forecast"]].rename(columns={"target_time": "time", "forecast": "value"})
        bt["series"] = "Backtest"
        parts.append(bt)
    chart = pd.concat(parts).sort_values("time")
    fig = px.line(chart, x="time", y="value", color="series", markers=False,
                  color_discrete_map={"Observed": BLUE, "Forecast": ORANGE, "Backtest": GREY},
                  labels={"time": "", "value": f"{name(metric)} {METRICS[metric][1]}", "series": ""})
    st.plotly_chart(fig, width="stretch")
    st.caption("Orange shows the live forecasts, placed at the hour they were made for. "
               "Grey shows backtests: forecasts made later for hours the system missed (for example during an outage).")

with tab2:
    st.subheader("Hazard alerts")
    if alerts.empty:
        st.success("No alerts have been raised so far.")
    else:
        latest_alerts = alerts.sort_values("run_time", ascending=False).drop_duplicates(["metric", "level"])
        for _, alert in latest_alerts.head(5).iterrows():
            with st.container(border=True):
                st.markdown(f"**⚠️ {alert['hazard']}**")
                st.caption(f"{name(alert['metric'])} forecast {alert['value']:.1f} (limit {alert['threshold']:.0f}). "
                           f"Raised on {alert['run_time']:%d %b at %I:%M %p}.")
                st.write(f"**General public:** {alert['general_public']}")
                st.write(f"**Sensitive groups:** {alert['sensitive_groups']}")
                st.write(f"**Outdoor workers:** {alert['outdoor_workers']}")
        st.write("**All alerts**")
        st.dataframe(alerts.sort_values("run_time", ascending=False)[
            ["run_time", "metric", "hazard", "value", "threshold", "text_source"]], hide_index=True)

with tab3:
    st.subheader("Data drift")
    if drift.empty:
        st.write("No drift checks yet.")
    else:
        latest_drift = drift[drift["run_time"] == drift["run_time"].max()]
        st.write(f"Latest check: {drift['run_time'].max():%d %b at %I:%M %p}. "
                 "A score above 0.25 means the last 7 days look different from the same weeks last year.")
        st.dataframe(latest_drift[["metric", "drift_type", "score", "threshold", "drifted", "action"]],
                     hide_index=True)
        metric = st.selectbox("Drift score over time", list(METRICS), format_func=name, key="drift")
        history = drift[(drift["metric"] == metric) & (drift["drift_type"] == "data")].sort_values("run_time")
        fig = px.line(history, x="run_time", y="score", markers=True, labels={"run_time": "", "score": "Drift score (PSI)"})
        fig.update_traces(line_color=BLUE)
        fig.add_hline(y=0.25, line_dash="dash", line_color=ORANGE, annotation_text="Threshold 0.25")
        st.plotly_chart(fig, width="stretch")

    st.subheader("LLM calls")
    if llm_calls.empty:
        st.write("No LLM calls yet.")
    else:
        failed = llm_calls[llm_calls["status"] == "failed"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Total calls", len(llm_calls), border=True)
        c2.metric("Failed calls", len(failed), border=True)
        c3.metric("Average time", f"{llm_calls['latency_ms'].mean() / 1000:.1f} s", border=True)
        st.write("**Failed calls**")
        if failed.empty:
            st.success("No failed calls so far.")
        else:
            st.dataframe(failed.sort_values("time", ascending=False)[["time", "agent", "error"]], hide_index=True)

with tab4:
    st.subheader("Exploring the data")
    metric = st.selectbox("Metric", list(METRICS), format_func=name, key="eda")
    unit = METRICS[metric][1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Average", f"{weather[metric].mean():.1f} {unit}", border=True)
    c2.metric("Lowest", f"{weather[metric].min():.1f} {unit}", border=True)
    c3.metric("Highest", f"{weather[metric].max():.1f} {unit}", border=True)

    eda = weather.assign(hour=weather["time"].dt.hour, month=weather["time"].dt.month)
    left, right = st.columns(2)
    by_hour = eda.groupby("hour", as_index=False)[metric].mean()
    fig = px.line(by_hour, x="hour", y=metric, markers=True, title="Average by hour of day",
                  labels={"hour": "Hour", metric: unit})
    fig.update_traces(line_color=BLUE)
    left.plotly_chart(fig, width="stretch")
    by_month = eda.groupby("month", as_index=False)[metric].mean()
    fig = px.bar(by_month, x="month", y=metric, title="Average by month", labels={"month": "Month", metric: unit})
    fig.update_traces(marker_color=BLUE)
    right.plotly_chart(fig, width="stretch")

    fig = px.histogram(eda, x=metric, nbins=40, title="How often each value occurs", labels={metric: unit})
    fig.update_traces(marker_color=BLUE)
    st.plotly_chart(fig, width="stretch")

    st.write("**How often the air is unhealthy**")
    share = eda["us_aqi"].apply(aqi_category).value_counts(normalize=True).mul(100).round(1)
    st.dataframe(share.rename("% of hours"))

with tab5:
    st.subheader("Models in use")
    models = latest.reset_index()[["metric", "model", "model_version"]]
    models["metric"] = models["metric"].map(name)
    st.dataframe(models, hide_index=True)
    st.caption("A model is used only if it beats the 24-hour baseline on RMSE, MAE and R². "
               "Otherwise the baseline (tomorrow = today) is used.")

    st.subheader("What drives the forecast (SHAP)")
    if explanations.empty:
        st.write("No explanations saved yet.")
    else:
        metric = st.selectbox("Metric", list(explanations["metric"].unique()), format_func=name, key="shap")
        top = explanations[explanations["metric"] == metric].sort_values("importance")
        fig = px.bar(top, x="importance", y="feature", orientation="h",
                     title=f"{name(metric)}: {top['model'].iloc[0]}, {top['method'].iloc[0]}",
                     labels={"importance": "Average impact", "feature": ""})
        fig.update_traces(marker_color=BLUE)
        st.plotly_chart(fig, width="stretch")
