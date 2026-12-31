import os, json, time, uuid, joblib, requests
import numpy as np, pandas as pd
import storage

fs, mr = None, None

GROQ_KEY = os.environ.get("GROQ_API_KEY", "")

TARGETS = ["temperature","humidity","wind_speed","wind_direction","precipitation",
           "precipitation_probability","uv_index","us_aqi"]
LIMITS = {"temperature": (-10, 55), "humidity": (0, 100), "wind_speed": (0, 150),
          "wind_direction": (0, 360), "precipitation": (0, 300),
          "precipitation_probability": (0, 100), "uv_index": (0, 15), "us_aqi": (0, 500)}

def pick_groq_model():
    try:
        r = requests.get("https://api.groq.com/openai/v1/models",
                         headers={"Authorization": f"Bearer {GROQ_KEY}"}, timeout=20)
        r.raise_for_status()
        ids = [m["id"] for m in r.json()["data"]]
        for wanted in ["llama-3.3-70b", "gpt-oss-120b", "llama-4", "gpt-oss-20b", "llama-3.1-8b", "llama"]:
            for i in ids:
                if wanted in i and not any(x in i for x in ["guard", "whisper", "tts"]):
                    return i
        return ids[0]
    except Exception as e:
        print("Could not list Groq models:", e)
        return "llama-3.3-70b-versatile"

GROQ_MODEL = "llama-3.3-70b-versatile"

def now_karachi():
    return pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("s")

def load_features():
    d = storage.read_table("weather_features", fs)
    return d.sort_values("time").reset_index(drop=True)

_model_cache = {}
def load_registered(metric):
    if metric not in _model_cache:
        path = None
        if mr is not None:
            try:
                best = storage.limit(300, lambda: max(mr.get_models("weather_" + metric), key=lambda v: v.version))
                path = storage.limit(600, best.download)
                version = int(best.version)
                val_rmse = float(best.training_metrics["rmse"])
                storage.save_model_backup(metric, path, version, {"RMSE": val_rmse})
                path = storage.model_folder(metric)
            except Exception as e:
                print(f"Model Registry failed for {metric}, using backup model:", str(e)[:200])
                path = None
        if path is None:
            path, saved = storage.load_model_backup(metric)
            if path is None:
                raise RuntimeError(f"No model for {metric} in Hopsworks or backup: run the Daily training workflow")
            version, val_rmse = int(saved["version"]), float(saved["val_rmse"])
        info = json.load(open(f"{path}/info.json"))
        art = {}
        kind = info["model_type"]
        if kind in ("RandomForest", "Ridge", "Prophet"):
            art["model"] = joblib.load(f"{path}/model.pkl")
        elif kind == "LSTM":
            import tensorflow as tf
            art["model"] = tf.keras.models.load_model(f"{path}/lstm.keras")
            art["scaler"] = joblib.load(f"{path}/scaler.pkl")
        info["val_rmse"] = val_rmse
        _model_cache[metric] = (info, version, art)
    return _model_cache[metric]

def call_llm(agent, prompt, logs):
    start = time.time()
    status, text, error = "success", None, ""
    try:
        r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                          headers={"Authorization": f"Bearer {GROQ_KEY}"},
                          json={"model": GROQ_MODEL, "temperature": 0.3,
                                "messages": [{"role": "user", "content": prompt}]},
                          timeout=30)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"].strip()
        if not text:
            raise ValueError("empty response")
    except Exception as e:
        status, error, text = "failed", str(e)[:500], None
    logs.append({"call_id": str(uuid.uuid4()), "time": now_karachi(), "agent": agent,
                 "model": GROQ_MODEL, "prompt": prompt, "response": text or "",
                 "latency_ms": int((time.time() - start) * 1000),
                 "status": status, "error": error})
    return text


def forecast_at(df, idx):
    latest = df.iloc[[idx]]
    base_time = latest["time"].iloc[0]
    target_time = base_time + pd.Timedelta(hours=24)
    rows = []
    for m in TARGETS:
        info, version, art = load_registered(m)
        kind, feats, i = info["model_type"], info["features"], info["target_index"]
        now = float(latest[m].iloc[0])
        if kind == "Baseline":
            pred = now
        elif kind in ("RandomForest", "Ridge"):
            pred = now + float(art["model"].predict(latest[feats])[0][i])
        elif kind == "Prophet":
            pred = float(art["model"].predict(pd.DataFrame({"ds": [target_time], "now": [now]}))["yhat"].iloc[0])
        elif kind == "LSTM":
            sc = art["scaler"]
            window = ((df[feats].iloc[idx - sc["L"] + 1:idx + 1] - sc["mean"]) / sc["std"]).values.astype("float32")
            change = art["model"].predict(window[None, :, :], verbose=0)[0][i]
            pred = now + float(change * sc["dstd"][i] + sc["dmean"][i])
        lo, hi = LIMITS[m]
        rows.append({"base_time": base_time, "target_time": target_time, "metric": m,
                     "model": kind, "model_version": version,
                     "current_value": round(now, 2), "forecast": round(float(np.clip(pred, lo, hi)), 2)})
    return rows


def forecast_agent(state):
    rows = forecast_at(state["features"], len(state["features"]) - 1)
    rows = [{"run_id": state["run_id"], "run_time": state["run_time"], **r} for r in rows]
    return {"forecasts": rows}


def backtest_forecasts(df, ledger, done_before, created_at, max_hours=168):
    start = df["time"].max() - pd.Timedelta(hours=max_hours)
    first_live = ledger["base_time"].min() if len(ledger) else df["time"].max()
    done = set(ledger["base_time"]) if len(ledger) else set()
    if len(done_before):
        done |= set(done_before["base_time"])
    rows = []
    for idx in range(len(df) - 1):
        t = df["time"].iloc[idx]
        if t < start or t < first_live or t in done:
            continue
        for r in forecast_at(df, idx):
            rows.append({"created_at": created_at, "run_type": "backtest", **r})
    return rows


RULES = [
    ("us_aqi", ">", 200, "Very unhealthy air", "very_unhealthy"),
    ("us_aqi", ">", 150, "Unhealthy air", "unhealthy"),
    ("us_aqi", ">", 100, "Air unhealthy for sensitive groups", "sensitive"),
    ("temperature", ">=", 40, "Extreme heat", "extreme"),
    ("temperature", ">=", 35, "Heat advisory", "advisory"),
    ("temperature", "<=", 8, "Unusual cold", "advisory"),
    ("humidity", ">=", 90, "Very high humidity (heat stress risk)", "advisory"),
    ("precipitation", ">=", 10, "Heavy rain (urban flooding risk)", "warning"),
    ("precipitation", ">=", 2, "Moderate rain", "advisory"),
    ("precipitation_probability", ">=", 70, "Rain likely", "advisory"),
    ("uv_index", ">=", 11, "Extreme UV", "extreme"),
    ("uv_index", ">=", 8, "Very high UV", "warning"),
    ("wind_speed", ">=", 60, "Gale-force wind", "warning"),
    ("wind_speed", ">=", 40, "Strong wind", "advisory"),
]

def check_rules(forecasts):
    alerts, seen = [], set()
    for f in forecasts:
        for metric, op, thr, hazard, level in RULES:
            if f["metric"] != metric or metric in seen:
                continue
            v = f["forecast"]
            hit = v > thr if op == ">" else v >= thr if op == ">=" else v <= thr
            if hit:
                seen.add(metric)
                alerts.append({"metric": metric, "level": level, "hazard": hazard,
                               "value": v, "threshold": float(thr), "target_time": f["target_time"]})
    return alerts

def fallback_alert_text(a):
    v, h = a["value"], a["hazard"]
    return {"general_public": f"{h} expected in Karachi (forecast {v}). Stay informed and limit exposure.",
            "sensitive_groups": f"{h}: children, older adults and people with heart or lung conditions should take extra care and avoid prolonged outdoor activity.",
            "outdoor_workers": f"{h}: take regular breaks in shade, drink water often and use protective equipment where needed."}

def alert_agent(state):
    alerts = check_rules(state["forecasts"])
    llm_logs = list(state.get("llm_logs", []))
    out = []
    for a in alerts:
        prompt = ("You write public weather alerts for Karachi, Pakistan. "
                  f"Hazard: {a['hazard']}. Metric: {a['metric']}. Forecast value in 24 hours: {a['value']} "
                  f"(threshold {a['threshold']}). Write three short alert messages (max 2 sentences each). "
                  'Reply ONLY with JSON: {"general_public": "...", "sensitive_groups": "...", "outdoor_workers": "..."}')
        text = call_llm("alert", prompt, llm_logs)
        msgs, source = None, "fallback"
        if text:
            try:
                start, end = text.find("{"), text.rfind("}") + 1
                parsed = json.loads(text[start:end])
                if all(k in parsed for k in ("general_public", "sensitive_groups", "outdoor_workers")):
                    msgs, source = parsed, "llm"
            except Exception:
                pass
        if msgs is None:
            msgs = fallback_alert_text(a)
        out.append({**a, "run_id": state["run_id"], "run_time": state["run_time"],
                    "general_public": str(msgs["general_public"]),
                    "sensitive_groups": str(msgs["sensitive_groups"]),
                    "outdoor_workers": str(msgs["outdoor_workers"]), "text_source": source})
    prev = {(p["metric"], p["level"]) for p in state.get("previous_alerts", [])}
    new_alert = any((a["metric"], a["level"]) not in prev for a in out)
    return {"alerts": out, "new_alert": new_alert, "llm_logs": llm_logs}


PSI_THRESHOLD = 0.25
MODEL_DRIFT_RATIO = 1.5

def psi(reference, recent, bins=10):
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    rec = np.histogram(recent, edges)[0] / len(recent)
    ref, rec = np.clip(ref, 1e-4, None), np.clip(rec, 1e-4, None)
    return float(np.sum((rec - ref) * np.log(rec / ref)))

def drift_agent(state):
    df, ledger = state["features"], state.get("ledger_history")
    last = df["time"].max()
    recent = df[df["time"] > last - pd.Timedelta(days=7)]
    year_ago = last - pd.Timedelta(days=365)
    reference = df[(df["time"] > year_ago - pd.Timedelta(days=21)) & (df["time"] <= year_ago + pd.Timedelta(days=7))]
    if len(reference) < 24 * 14:
        reference = df[(df["time"] <= last - pd.Timedelta(days=7)) & (df["time"] > last - pd.Timedelta(days=37))]
    events = []
    for m in TARGETS:
        score = psi(reference[m].values, recent[m].values)
        events.append({"metric": m, "drift_type": "data", "score": round(score, 4),
                       "threshold": PSI_THRESHOLD, "drifted": score > PSI_THRESHOLD})

    if ledger is not None and len(ledger):
        actual = df[["time"] + TARGETS].melt("time", var_name="metric", value_name="actual")
        joined = ledger.merge(actual, left_on=["target_time", "metric"], right_on=["time", "metric"])
        joined = joined[joined["target_time"] > last - pd.Timedelta(days=7)]
    else:
        joined = pd.DataFrame(columns=["metric", "forecast", "actual"])
    for m in TARGETS:
        j = joined[joined["metric"] == m]
        if len(j) < 24:
            continue
        recent_rmse = float(np.sqrt(np.mean((j["forecast"] - j["actual"]) ** 2)))
        ratio = recent_rmse / max(load_registered(m)[0]["val_rmse"], 1e-6)
        events.append({"metric": m, "drift_type": "model", "score": round(ratio, 4),
                       "threshold": MODEL_DRIFT_RATIO, "drifted": ratio > MODEL_DRIFT_RATIO})

    retrain = any(e["drifted"] for e in events)
    for e in events:
        e.update({"run_id": state["run_id"], "run_time": state["run_time"],
                  "action": "retraining requested, team alerted" if e["drifted"] else "none"})
    if retrain:
        print("DRIFT ALERT:", [(e["metric"], e["drift_type"], e["score"]) for e in events if e["drifted"]])
    return {"drift_events": events, "retrain": retrain}


def fallback_report(forecasts, alerts):
    f = {r["metric"]: r["forecast"] for r in forecasts}
    t = forecasts[0]["target_time"].strftime("%d %b %Y, %I %p")
    text = (f"Karachi weather outlook for {t}: temperature around {f['temperature']}°C, "
            f"humidity {f['humidity']}%, wind {f['wind_speed']} km/h, UV index {f['uv_index']}, "
            f"rain {f['precipitation']} mm ({f['precipitation_probability']}% chance), "
            f"AQI {f['us_aqi']} (US EPA scale). ")
    text += ("Alerts: " + "; ".join(a["hazard"] for a in alerts) + ".") if alerts else "No weather alerts are in effect."
    return text

UNITS = {"temperature": "°C", "humidity": "%", "wind_speed": "km/h", "wind_direction": "° (direction)",
         "precipitation": "mm", "precipitation_probability": "% chance of rain",
         "uv_index": "(UV index)", "us_aqi": "(AQI, US EPA scale)"}

def compass(deg):
    names = ["north", "north-northeast", "northeast", "east-northeast", "east", "east-southeast",
             "southeast", "south-southeast", "south", "south-southwest", "southwest", "west-southwest",
             "west", "west-northwest", "northwest", "north-northwest"]
    return names[int((deg % 360) / 22.5 + 0.5) % 16]

def report_agent(state):
    llm_logs = list(state.get("llm_logs", []))
    facts = ", ".join(f"{r['metric'].replace('_', ' ')}: {r['forecast']} {UNITS[r['metric']]}"
                      + (f" (from the {compass(r['forecast'])})" if r["metric"] == "wind_direction" else "")
                      for r in state["forecasts"])
    alerts = ", ".join(a["hazard"] for a in state["alerts"]) or "none"
    prompt = ("Write a short news-style weather report (about 120 words) for Karachi, Pakistan, "
              f"for {state['forecasts'][0]['target_time']:%d %B %Y, %I %p}. "
              f"Forecast values: {facts}. Active alerts: {alerts}. "
              "This is a forecast, so write in the future tense. Use only these numbers, write them naturally in sentences, and do not use brackets, "
              "curly braces or variable names. Plain text only, no headings.")
    text = call_llm("weather_report", prompt, llm_logs)
    source = "llm" if text else "fallback"
    report = {"run_id": state["run_id"], "run_time": state["run_time"],
              "report": text or fallback_report(state["forecasts"], state["alerts"]),
              "source": source,
              "trigger": "new alert" if state.get("new_alert") else "daily"}
    return {"report": report, "llm_logs": llm_logs}


from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END

class WeatherState(TypedDict, total=False):
    run_id: str
    run_time: pd.Timestamp
    features: pd.DataFrame
    ledger_history: Optional[pd.DataFrame]
    previous_alerts: list
    force_report: bool
    forecasts: list
    alerts: list
    new_alert: bool
    drift_events: list
    retrain: bool
    report: Optional[dict]
    llm_logs: list

def report_needed(state):
    return "report" if (state.get("new_alert") or state.get("force_report")) else "end"

g = StateGraph(WeatherState)
g.add_node("forecast", forecast_agent)
g.add_node("alert", alert_agent)
g.add_node("drift", drift_agent)
g.add_node("report", report_agent)
g.add_edge(START, "forecast")
g.add_edge("forecast", "alert")
g.add_edge("alert", "drift")
g.add_conditional_edges("drift", report_needed, {"report": "report", "end": END})
g.add_edge("report", END)
graph = g.compile()


def read_fg(name):
    return storage.read_table(name, fs)

def run_agents(force_report=False):
    run_time = now_karachi()
    ledger = read_fg("forecast_ledger")
    alerts_hist = read_fg("alert_log")
    prev = []
    if alerts_hist is not None and len(alerts_hist):
        prev = alerts_hist[alerts_hist["run_time"] == alerts_hist["run_time"].max()].to_dict("records")
    state = {"run_id": run_time.strftime("%Y%m%d%H%M%S"), "run_time": run_time,
             "features": load_features(), "ledger_history": ledger,
             "previous_alerts": prev, "force_report": force_report, "llm_logs": [], "report": None}
    return graph.invoke(state)


def _clean(d):
    d = d.copy()
    for c in d.columns:
        if d[c].dtype == bool:
            d[c] = d[c].astype(bool)
        elif pd.api.types.is_integer_dtype(d[c]):
            d[c] = d[c].astype("int64")
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].astype("float64")
        elif pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = pd.to_datetime(d[c])
        else:
            d[c] = d[c].astype(str)
    return d

def save(name, rows, pk, event_time, desc):
    global fs
    if not rows:
        return
    if not storage.save_table(name, _clean(pd.DataFrame(rows)), fs, desc):
        fs = None

def save_logs(result):
    save("forecast_ledger", result["forecasts"], ["run_id", "metric"], "run_time",
         "Every 24h-ahead forecast made by the Forecast Agent")
    save("alert_log", result["alerts"], ["run_id", "metric"], "run_time",
         "Alerts raised by the Alert Agent")
    save("drift_log", result["drift_events"], ["run_id", "metric", "drift_type"], "run_time",
         "Data and model drift checks by the Drift Agent")
    save("agent_call_log", result["llm_logs"], ["call_id"], "time",
         "Every LLM call: prompt, response, latency, status (failed = failure log)")
    if result.get("report"):
        save("weather_reports", [result["report"]], ["run_id"], "run_time",
             "News-style weather reports")

def report_due():
    reports = read_fg("weather_reports")
    if reports is None or not len(reports):
        return True
    return reports["run_time"].max() < now_karachi() - pd.Timedelta(hours=24)

def retrain_recently_requested():
    drift = read_fg("drift_log")
    if drift is None or not len(drift):
        return False
    asked = drift[drift["action"] != "none"]
    return len(asked) > 0 and asked["run_time"].max() > now_karachi() - pd.Timedelta(hours=24)

def request_retraining():
    token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if not token or not repo:
        print("Retraining requested (not running on GitHub, so no workflow was started)")
        return
    r = requests.post(f"https://api.github.com/repos/{repo}/actions/workflows/daily_training.yml/dispatches",
                      headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                      json={"ref": "main"}, timeout=30)
    print("Training workflow triggered:", r.status_code)

def main():
    global fs, mr, GROQ_MODEL
    fs, mr = storage.connect_if_active()
    GROQ_MODEL = pick_groq_model()
    print("Using Groq model:", GROQ_MODEL)

    already_asked = retrain_recently_requested()
    result = run_agents(force_report=report_due())

    for f in result["forecasts"]:
        print(f"{f['metric']:26} {f['model']:12} now {f['current_value']:>7}  ->  24h {f['forecast']:>7}")
    print("Alerts:", [a["hazard"] for a in result["alerts"]] or "none")
    if result.get("report"):
        print("Report (" + result["report"]["source"] + "):", result["report"]["report"])
    print("LLM calls:", [(l["agent"], l["status"]) for l in result["llm_logs"]])

    if result["retrain"] and already_asked:
        for e in result["drift_events"]:
            if e["drifted"]:
                e["action"] = "drift logged, retraining already requested in the last 24h"
    save_logs(result)

    ledger = pd.concat([result.get("ledger_history"), pd.DataFrame(result["forecasts"])], ignore_index=True)
    backtests = backtest_forecasts(result["features"], ledger, read_fg("backtest_ledger"), result["run_time"])
    if backtests:
        hours = sorted({r["base_time"] for r in backtests})
        print(f"Backtest forecasts for {len(hours)} missed hour(s): {hours[0]} -> {hours[-1]}")
        save("backtest_ledger", backtests, ["base_time", "metric"], "created_at",
             "Forecasts made after the fact for hours with no live run (backtests)")
    if result["retrain"] and not already_asked:
        request_retraining()


if __name__ == "__main__":
    main()
