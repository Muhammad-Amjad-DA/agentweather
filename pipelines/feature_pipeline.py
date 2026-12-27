import os
import requests
import pandas as pd
import hopsworks

LAT, LON = 24.86, 67.01
RAW_COLS = ["temperature", "humidity", "wind_speed", "wind_direction", "precipitation",
            "pm2_5", "pm10", "precipitation_probability", "uv_index", "us_aqi"]


def fetch_openweather():
    key = os.environ["OPENWEATHER_KEY"]
    w = requests.get("https://api.openweathermap.org/data/2.5/weather",
                     params={"lat": LAT, "lon": LON, "appid": key, "units": "metric"}, timeout=30).json()
    p = requests.get("https://api.openweathermap.org/data/2.5/air_pollution",
                     params={"lat": LAT, "lon": LON, "appid": key}, timeout=30).json()
    return {"temperature": w["main"]["temp"],
            "humidity": w["main"]["humidity"],
            "wind_speed": w["wind"]["speed"] * 3.6,
            "wind_direction": w["wind"]["deg"],
            "precipitation": w.get("rain", {}).get("1h", 0),
            "pm2_5": p["list"][0]["components"]["pm2_5"],
            "pm10": p["list"][0]["components"]["pm10"]}


def fetch_open_meteo():
    f = requests.get("https://api.open-meteo.com/v1/forecast",
                     params={"latitude": LAT, "longitude": LON, "timezone": "Asia/Karachi",
                             "current": "precipitation_probability,uv_index"}, timeout=30).json()
    a = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality",
                     params={"latitude": LAT, "longitude": LON, "timezone": "Asia/Karachi",
                             "current": "us_aqi"}, timeout=30).json()
    return {"precipitation_probability": f["current"]["precipitation_probability"],
            "uv_index": f["current"]["uv_index"],
            "us_aqi": a["current"]["us_aqi"]}


def fetch_live_row():
    row = {"time": pd.Timestamp.now(tz="Asia/Karachi").floor("h").tz_localize(None)}
    for name, source in [("OpenWeather", fetch_openweather), ("Open-Meteo", fetch_open_meteo)]:
        try:
            row.update(source())
        except Exception as e:
            print(f"{name} failed: {e}")
    return pd.DataFrame([row])


def fetch_missing_hours(start, end):
    dates = {"latitude": LAT, "longitude": LON, "timezone": "Asia/Karachi",
             "start_date": start.strftime("%Y-%m-%d"), "end_date": end.strftime("%Y-%m-%d")}
    w = requests.get("https://historical-forecast-api.open-meteo.com/v1/forecast", timeout=60, params={
        **dates, "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,"
                           "precipitation,precipitation_probability,uv_index"}).json()
    a = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", timeout=60,
                     params={**dates, "hourly": "pm2_5,pm10,us_aqi"}).json()
    df = pd.DataFrame(w["hourly"]).rename(columns={
        "temperature_2m": "temperature", "relative_humidity_2m": "humidity",
        "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_direction"})
    df = df.merge(pd.DataFrame(a["hourly"]), on="time", how="left")
    df["time"] = pd.to_datetime(df["time"])
    return df[(df["time"] > start) & (df["time"] < end)]


def add_features(df):
    df["hour"] = df["time"].dt.hour
    df["day"] = df["time"].dt.day
    df["month"] = df["time"].dt.month
    for m in RAW_COLS:
        df[m + "_change_1h"] = df[m].diff().fillna(0)
        df[m + "_avg_24h"] = df[m].rolling(24, min_periods=1).mean()
    return df


def set_output(new_rows):
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            f.write(f"new={new_rows}\n")


def match_types(new, reference):
    new = new[reference.columns].copy()
    for c in reference.columns:
        if pd.api.types.is_integer_dtype(reference[c]):
            new[c] = new[c].round().astype(reference[c].dtype)
        elif c != "time":
            new[c] = new[c].astype(reference[c].dtype)
    return new


def read_recent(fg, days=7):
    cutoff = (pd.Timestamp.now(tz="Asia/Karachi") - pd.Timedelta(days=days)).tz_localize(None).to_pydatetime()
    try:
        df = fg.filter(fg.time >= cutoff).read()
    except Exception as e:
        print("Recent read failed, reading full table:", e)
        df = fg.read()
    if df.empty:
        df = fg.read()
    return df


def main():
    project = hopsworks.login(project="Agent_Weather_project", host="eu-west.cloud.hopsworks.ai",
                              port=443, api_key_value=os.environ["HOPSWORKS_KEY"])
    fs = project.get_feature_store()
    raw_fg = fs.get_feature_group("weather_raw", version=1)
    feat_fg = fs.get_feature_group("weather_features", version=1)

    history = read_recent(raw_fg)
    if history["time"].dt.tz is not None:
        history["time"] = history["time"].dt.tz_localize(None)
    history = history.sort_values("time")
    last_stored = history["time"].max()
    recent = history[history["time"] > last_stored - pd.Timedelta(days=3)]

    live = fetch_live_row()
    if live["time"].iloc[0] <= last_stored:
        print("This hour is already stored:", last_stored)
        set_output("false")
        return
    gap = live["time"].iloc[0] - last_stored
    missing = pd.DataFrame()
    if gap > pd.Timedelta(hours=6):
        print("Filling missed hours from Open-Meteo:", last_stored, "->", live["time"].iloc[0])
        missing = fetch_missing_hours(last_stored, live["time"].iloc[0])
    df = pd.concat([recent, missing, live], ignore_index=True)

    df = df.set_index("time").reindex(pd.date_range(df["time"].min(), df["time"].max(), freq="h"))
    df.index.name = "time"
    df[RAW_COLS] = df[RAW_COLS].interpolate(method="time", limit=6).ffill()
    df = df.reset_index()
    df["time_id"] = (df["time"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)

    df = add_features(df)

    new = df[df["time"] > last_stored]
    raw_fg.insert(match_types(new, history), write_options={"wait_for_job": True})
    feat_fg.insert(match_types(new, read_recent(feat_fg)), write_options={"wait_for_job": True})
    set_output("true")
    print(f"Stored {len(new)} new hour(s): {new['time'].min()} -> {new['time'].max()}")


if __name__ == "__main__":
    main()
