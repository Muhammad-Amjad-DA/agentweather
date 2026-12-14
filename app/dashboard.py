import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AgentWeather Karachi", page_icon="🌤️", layout="wide")

LABELS = {"temperature": ("Temperature", "°C"), "humidity": ("Humidity", "%"),
          "wind_speed": ("Wind speed", "km/h"), "wind_direction": ("Wind direction", "°"),
          "precipitation": ("Rain", "mm"), "precipitation_probability": ("Rain chance", "%"),
          "uv_index": ("UV index", ""), "us_aqi": ("AQI (US EPA)", "")}
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
AQI_BANDS = [(50, "Good", "good", "🟢"), (100, "Moderate", "warning", "🟡"),
             (150, "Unhealthy for sensitive groups", "serious", "🟠"),
             (200, "Unhealthy", "critical", "🔴"), (300, "Very unhealthy", "critical", "🟣"),
             (500, "Hazardous", "critical", "🟤")]
LEVEL_STATUS = {"advisory": "warning", "sensitive": "serious", "warning": "serious",
                "unhealthy": "critical", "very_unhealthy": "critical", "extreme": "critical"}
CHART = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
             margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
             legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))


def aqi_band(v):
    for limit, name, status, icon in AQI_BANDS:
        if v <= limit:
            return name, status, icon
    return AQI_BANDS[-1][1:]


def compass(deg):
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int((deg % 360) / 22.5 + 0.5) % 16]


def label(m):
    return LABELS.get(m, (m, ""))[0]


@st.cache_resource
def connect():
    import hopsworks
    project = hopsworks.login(project="Agent_Weather_project", host="eu-west.cloud.hopsworks.ai",
                              port=443, api_key_value=st.secrets["HOPSWORKS_KEY"])
    return project.get_feature_store()


@st.cache_data(ttl=900, show_spinner="Loading data from Hopsworks...")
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

if raw.empty or ledger.empty:
    st.title("AgentWeather: Karachi")
    st.warning("No data yet. The hourly pipeline fills this page.")
    st.stop()

raw = raw.sort_values("time")
latest_run_time = ledger["run_time"].max()
latest = ledger[ledger["run_time"] == latest_run_time].set_index("metric")
target = latest["target_time"].iloc[0]
now_row = raw.iloc[-1]

with st.sidebar:
    st.header("🌤️ AgentWeather")
    st.caption("Karachi, Pakistan · 24.86°N, 67.01°E")
    if st.button("🔄 Refresh data", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.subheader("System status")
    st.markdown(f"**Latest data hour:** {raw['time'].max():%d %b, %I %p}")
    st.markdown(f"**Latest agent run:** {latest_run_time:%d %b, %I:%M %p}")
    next_run = (pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h") + pd.Timedelta(hours=1, minutes=7))
    st.markdown(f"**Next hourly run:** ~{next_run:%I:%M %p}")
    st.markdown(f"**Hourly runs logged:** {ledger['run_id'].nunique()}")
    st.markdown(f"**Hours of data:** {len(raw):,}")
    st.subheader("How it works")
    st.markdown("1. **Every hour** GitHub Actions fetches OpenWeather + Open-Meteo data and stores features in Hopsworks.\n"
                "2. **4 agents** (LangGraph) forecast, raise alerts, check drift and write the report.\n"
                "3. **Every night** the models retrain and replace the current one only if better.")
    st.caption("Times are Karachi time (PKT). AQI uses the US EPA scale.")

st.title("AgentWeather: Karachi 24-hour forecast")
st.caption(f"Forecast made {latest_run_time:%d %b %Y, %I:%M %p} for **{target:%A %d %b, %I %p}**.")

aqi_now = float(latest.loc["us_aqi", "forecast"]) if "us_aqi" in latest.index else float(now_row["us_aqi"])
band, status, icon = aqi_band(aqi_now)
active = alerts[alerts["run_time"] == alerts["run_time"].max()] if not alerts.empty else alerts
banner = f"{icon} **Air quality tomorrow: {band}** (AQI {aqi_now:.0f})"
if not active.empty and active["run_time"].max() == latest_run_time:
    banner += " · ⚠️ Active alerts: " + ", ".join(active["hazard"])
{"good": st.success, "warning": st.info, "serious": st.warning, "critical": st.error}[status](banner)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📈 Forecast", "🚨 Agent activity", "🎯 Accuracy",
                                              "🧭 Drift & LLM calls", "🔍 EDA", "🧠 Models"])

with tab1:
    cols = st.columns(4)
    for i, (m, (name, unit)) in enumerate(LABELS.items()):
        if m not in latest.index:
            continue
        r = latest.loc[m]
        value = f"{r['forecast']:g} {unit}"
        if m == "wind_direction":
            value = f"{r['forecast']:.0f}° {compass(r['forecast'])}"
        if m == "us_aqi":
            value = f"{r['forecast']:.0f} · {aqi_band(r['forecast'])[0].split(' for')[0]}"
        cols[i % 4].metric(f"{name} in 24h", value, f"{r['forecast'] - r['current_value']:+.1f} vs now",
                           delta_color="inverse" if m == "us_aqi" else "normal", border=True,
                           help=f"Now: {r['current_value']:g} {unit} · Model: {r['model']} v{r['model_version']}")

    st.subheader("📰 Weather report")
    if reports.empty:
        st.info("No report yet.")
    else:
        reps = reports.sort_values("run_time", ascending=False)
        options = list(range(len(reps)))
        pick_rep = st.selectbox("Report", options, format_func=lambda i: f"{reps.iloc[i]['run_time']:%d %b, %I:%M %p} · {reps.iloc[i]['trigger']}"
                                + (" (latest)" if i == 0 else ""))
        rep = reps.iloc[pick_rep]
        with st.container(border=True):
            st.write(rep["report"])
            st.caption(f"Written by {'the LLM (Groq)' if rep['source'] == 'llm' else 'the fallback template'} · trigger: {rep['trigger']}")

    st.subheader("📊 History and forecast")
    c1, c2 = st.columns([2, 1])
    picks = c1.multiselect("Metrics", list(LABELS), default=["temperature"], format_func=label, max_selections=3)
    days = c2.slider("Days of history", 1, 30, 7)
    start = raw["time"].max() - pd.Timedelta(days=days)
    hist = raw[raw["time"] > start]
    colors = [BLUE, AQUA, VIOLET]
    for k, m in enumerate(picks or ["temperature"]):
        fig = go.Figure()
        fig.add_scatter(x=hist["time"], y=hist[m], name="Observed", line=dict(color=colors[k], width=2))
        fc = ledger[(ledger["metric"] == m) & (ledger["target_time"] > start)].sort_values("target_time")
        fig.add_scatter(x=fc["target_time"], y=fc["forecast"], name="Forecast (made 24h earlier)",
                        mode="lines+markers", line=dict(color=ORANGE, width=2, dash="dot"), marker=dict(size=8))
        fig.add_vline(x=raw["time"].max(), line_dash="dash", line_color="#9c9c9c")
        fig.update_layout(title=f"{label(m)} ({LABELS[m][1] or 'index'})", height=330, **CHART)
        fig.update_xaxes(rangeslider_visible=False, showgrid=False)
        st.plotly_chart(fig, width="stretch")
    st.caption("Grey dashed line = now. Orange = what the system forecast 24 hours earlier for each hour.")

with tab2:
    if alerts.empty:
        st.success("No alerts have been raised yet.")
    else:
        last24 = alerts[alerts["run_time"] > alerts["run_time"].max() - pd.Timedelta(hours=24)]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Alerts (last 24h)", len(last24), border=True)
        k2.metric("Alerts (all time)", len(alerts), border=True)
        k3.metric("Metrics affected", alerts["metric"].nunique(), border=True)
        k4.metric("Written by LLM", f"{(alerts['text_source'] == 'llm').mean() * 100:.0f}%", border=True)

        st.subheader("Latest alerts")
        f1, f2 = st.columns(2)
        sel_m = f1.multiselect("Metric", sorted(alerts["metric"].unique()), format_func=label)
        sel_l = f2.multiselect("Level", sorted(alerts["level"].unique()))
        view = alerts.copy()
        if sel_m:
            view = view[view["metric"].isin(sel_m)]
        if sel_l:
            view = view[view["level"].isin(sel_l)]
        for _, a in view.sort_values("run_time", ascending=False).drop_duplicates(["metric", "level"]).head(5).iterrows():
            with st.container(border=True):
                st.markdown(f"### ⚠️ {a['hazard']}")
                st.caption(f"{label(a['metric'])} forecast **{a['value']:g}** (threshold {a['threshold']:g}) · "
                           f"for {a['target_time']:%d %b, %I %p} · raised {a['run_time']:%d %b, %I:%M %p} · text: {a['text_source']}")
                t1, t2, t3 = st.tabs(["👥 General public", "🫁 Sensitive groups", "👷 Outdoor workers"])
                t1.write(a["general_public"])
                t2.write(a["sensitive_groups"])
                t3.write(a["outdoor_workers"])

        st.subheader("Alert timeline")
        tl = view.assign(status=view["level"].map(LEVEL_STATUS).fillna("warning"), name=view["metric"].map(label))
        fig = px.scatter(tl, x="run_time", y="name", color="status", color_discrete_map=STATUS,
                         hover_data={"hazard": True, "value": True, "threshold": True, "status": False, "name": False},
                         labels={"run_time": "Raised at", "name": ""})
        fig.update_traces(marker=dict(size=12, line=dict(width=2, color="#191919")))
        fig.update_layout(height=300, **{**CHART, "hovermode": "closest"})
        st.plotly_chart(fig, width="stretch")
        with st.expander("All alerts (table)"):
            st.dataframe(view.sort_values("run_time", ascending=False)[
                ["run_time", "metric", "level", "hazard", "value", "threshold", "text_source"]], hide_index=True)

with tab3:
    actual = raw[["time"] + list(LABELS)].melt("time", var_name="metric", value_name="actual")
    checked = ledger.merge(actual, left_on=["target_time", "metric"], right_on=["time", "metric"])
    if checked.empty:
        st.info("Forecasts are checked against reality once their target hour has passed (24 hours after the first run).")
    else:
        checked["error"] = checked["forecast"] - checked["actual"]
        checked["abs_error"] = checked["error"].abs()
        st.caption(f"{len(checked):,} forecasts verified so far. Each forecast is compared with what actually happened 24 hours later.")
        summary = checked.groupby("metric").agg(forecasts=("error", "size"), MAE=("abs_error", "mean"),
                                                bias=("error", "mean")).round(2).reset_index()
        summary["metric"] = summary["metric"].map(label)
        c1, c2 = st.columns([1, 1])
        c1.dataframe(summary, hide_index=True, width="stretch")
        pick_a = c2.selectbox("Metric to inspect", list(LABELS), format_func=label, key="acc")
        one = checked[checked["metric"] == pick_a]
        lo, hi = min(one["actual"].min(), one["forecast"].min()), max(one["actual"].max(), one["forecast"].max())
        fig = px.scatter(one, x="actual", y="forecast", hover_data=["target_time"],
                         labels={"actual": "Actual", "forecast": "Forecast"})
        fig.update_traces(marker=dict(size=9, color=BLUE, line=dict(width=2, color="#191919")))
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color="#9c9c9c", dash="dash"))
        fig.update_layout(title=f"{label(pick_a)}: forecast vs actual (dashed = perfect)", height=340,
                          **{**CHART, "hovermode": "closest"})
        c2.plotly_chart(fig, width="stretch")

with tab4:
    st.subheader("Data drift (PSI, last 7 days vs the same weeks last year)")
    if drift.empty:
        st.info("No drift checks yet.")
    else:
        d = drift[drift["drift_type"] == "data"].copy()
        d["name"] = d["metric"].map(label)
        fig = px.density_heatmap(d, x="run_time", y="name", z="score", histfunc="max",
                                 color_continuous_scale=["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"],
                                 labels={"run_time": "Check time", "name": "", "score": "PSI"})
        fig.update_layout(height=340, **{**CHART, "hovermode": "closest"})
        st.plotly_chart(fig, width="stretch")
        st.caption("Darker = bigger shift. Above 0.25 counts as drift and requests retraining (at most once a day).")
        last = drift[drift["run_time"] == drift["run_time"].max()].copy()
        last["status"] = last["drifted"].map({True: "🔴 drift", False: "🟢 stable"})
        st.dataframe(last[["metric", "drift_type", "score", "threshold", "status", "action"]], hide_index=True,
                     width="stretch")
        asked = drift[drift["action"].str.startswith("retraining")]
        st.metric("Retraining requests sent", asked["run_id"].nunique(), border=True)

    st.subheader("LLM calls (Groq)")
    if calls.empty:
        st.info("No LLM calls yet.")
    else:
        calls = calls.sort_values("time")
        failed = calls[calls["status"] == "failed"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total calls", len(calls), border=True)
        c2.metric("Success rate", f"{(calls['status'] == 'success').mean() * 100:.0f}%", border=True)
        c3.metric("Failed calls", len(failed), border=True)
        c4.metric("Median latency", f"{calls['latency_ms'].median():.0f} ms", border=True)
        fig = px.scatter(calls, x="time", y="latency_ms", color="agent", symbol="status",
                         color_discrete_sequence=[BLUE, ORANGE], labels={"latency_ms": "Latency (ms)", "time": ""})
        fig.update_traces(marker=dict(size=10, line=dict(width=2, color="#191919")))
        fig.update_layout(height=300, **{**CHART, "hovermode": "closest"})
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Failure log**")
        if failed.empty:
            st.success("No failed LLM calls. The template fallback has not been needed.")
        else:
            st.dataframe(failed.sort_values("time", ascending=False)[["time", "agent", "model", "error"]], hide_index=True)
        with st.expander("Inspect a call (prompt and response)"):
            recent_calls = calls.sort_values("time", ascending=False).head(50).reset_index(drop=True)
            i = st.selectbox("Call", recent_calls.index,
                             format_func=lambda i: f"{recent_calls.loc[i, 'time']:%d %b %I:%M %p} · {recent_calls.loc[i, 'agent']} · {recent_calls.loc[i, 'status']}")
            st.markdown("**Prompt**")
            st.code(recent_calls.loc[i, "prompt"], language=None, wrap_lines=True)
            st.markdown("**Response**")
            st.code(recent_calls.loc[i, "response"] or recent_calls.loc[i, "error"], language=None, wrap_lines=True)

with tab5:
    c1, c2 = st.columns([1, 2])
    m = c1.selectbox("Metric", list(LABELS), format_func=label, key="eda")
    rng = c2.slider("Period", raw["time"].min().date(), raw["time"].max().date(),
                    (raw["time"].min().date(), raw["time"].max().date()))
    e = raw[(raw["time"].dt.date >= rng[0]) & (raw["time"].dt.date <= rng[1])].copy()
    e["hour"], e["month"] = e["time"].dt.hour, e["time"].dt.month
    s = e[m].describe()
    k = st.columns(4)
    k[0].metric("Average", f"{s['mean']:.1f}", border=True)
    k[1].metric("Minimum", f"{s['min']:.1f}", border=True)
    k[2].metric("Maximum", f"{s['max']:.1f}", border=True)
    k[3].metric("Similar to 24h earlier", f"{e[m].autocorr(24):.2f}", border=True,
                help="Lag-24h autocorrelation: close to 1 means tomorrow looks like today")

    a, b = st.columns(2)
    daily = e.set_index("time")[m].resample("D").agg(["mean", "min", "max"]).reset_index()
    fig = go.Figure()
    fig.add_scatter(x=daily["time"], y=daily["max"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=daily["time"], y=daily["min"], fill="tonexty", fillcolor="rgba(51,140,237,0.2)",
                    line=dict(width=0), name="Daily range")
    fig.add_scatter(x=daily["time"], y=daily["mean"], line=dict(color=BLUE, width=2), name="Daily average")
    fig.update_layout(title="Trend", height=320, **CHART)
    a.plotly_chart(fig, width="stretch")

    fig = px.histogram(e, x=m, nbins=40, color_discrete_sequence=[BLUE], labels={m: label(m)})
    fig.update_traces(marker_line_width=2, marker_line_color="#191919")
    fig.update_layout(title="Distribution", height=320, bargap=0.05, **{**CHART, "hovermode": "closest"})
    b.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    hm = e.pivot_table(index="hour", columns="month", values=m, aggfunc="mean")
    fig = px.imshow(hm, aspect="auto", origin="lower",
                    color_continuous_scale=["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"],
                    labels={"x": "Month", "y": "Hour of day", "color": label(m)})
    fig.update_layout(title="Daily cycle by month", height=360, **{**CHART, "hovermode": "closest"})
    a.plotly_chart(fig, width="stretch")

    corr = e[list(LABELS) + ["pm2_5", "pm10"]].corr().round(2)
    fig = px.imshow(corr, text_auto=True, zmin=-1, zmax=1, aspect="auto",
                    color_continuous_scale=[[0, "#257de0"], [0.5, "#383838"], [1, "#ec4647"]])
    fig.update_layout(title="Correlation between metrics", height=360, **{**CHART, "hovermode": "closest"})
    b.plotly_chart(fig, width="stretch")

    cats = pd.cut(e["us_aqi"], [0] + [x[0] for x in AQI_BANDS], labels=[x[1] for x in AQI_BANDS], include_lowest=True)
    share = cats.value_counts(normalize=True).mul(100).round(1).reindex([x[1] for x in AQI_BANDS]).reset_index()
    share.columns = ["category", "percent"]
    share["status"] = [x[2] for x in AQI_BANDS]
    fig = px.bar(share, x="percent", y="category", color="status", color_discrete_map=STATUS, orientation="h",
                 text="percent", labels={"percent": "% of hours", "category": ""})
    fig.update_traces(texttemplate="%{text}%", textposition="outside", marker_line_width=2, marker_line_color="#191919")
    fig.update_layout(title="How often the air is unhealthy (AQI category share)", height=330, showlegend=False,
                      **{**CHART, "hovermode": "closest"})
    st.plotly_chart(fig, width="stretch")

with tab6:
    st.subheader("Models in use")
    used = latest.reset_index()[["metric", "model", "model_version"]]
    used["metric"] = used["metric"].map(label)
    used["why"] = used["model"].map(lambda k: "Did not beat the 24h baseline on RMSE, MAE and R² together"
                                    if k == "Baseline" else "Beat the 24h baseline on RMSE, MAE and R²")
    st.dataframe(used, hide_index=True, width="stretch")
    st.caption("A model replaces the current one only when it scores better on the same validation data. Training runs nightly at 2:23 AM.")

    st.subheader("What drives each forecast")
    if shap.empty:
        st.info("No explanations saved yet.")
    else:
        m = st.radio("Metric", list(shap["metric"].unique()), format_func=label, horizontal=True)
        s = shap[shap["metric"] == m].sort_values("importance")
        fig = px.bar(s, x="importance", y="feature", orientation="h", color_discrete_sequence=[BLUE],
                     labels={"importance": "Average impact on the 24h change", "feature": ""})
        fig.update_traces(marker_line_width=2, marker_line_color="#191919")
        fig.update_layout(title=f"{label(m)} · {s['model'].iloc[0]} v{s['version'].iloc[0]} · {s['method'].iloc[0]}",
                          height=420, **{**CHART, "hovermode": "closest"})
        st.plotly_chart(fig, width="stretch")
        st.caption("SHAP for Ridge and RandomForest, permutation importance for the LSTM. "
                   "Features ending in _avg_24h are 24-hour averages, _change_1h is the change from the previous hour.")
