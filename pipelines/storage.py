import os, json, signal, shutil
import pandas as pd

BACKUP = "backup"
PROJECT = "Agent_Weather_project"
HOST = "eu-west.cloud.hopsworks.ai"

TABLES = {
    "weather_raw": ("time", ["time_id"]),
    "weather_features": ("time", ["time_id"]),
    "forecast_ledger": ("run_time", ["run_id", "metric"]),
    "backtest_ledger": ("created_at", ["base_time", "metric"]),
    "alert_log": ("run_time", ["run_id", "metric"]),
    "weather_reports": ("run_time", ["run_id"]),
    "drift_log": ("run_time", ["run_id", "metric", "drift_type"]),
    "agent_call_log": ("time", ["call_id"]),
}


class NoAnswer(Exception):
    pass


def limit(seconds, func, *args, **kwargs):
    def stop(signum, frame):
        raise NoAnswer(f"no answer from Hopsworks in {seconds} s")
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        return func(*args, **kwargs)
    finally:
        signal.alarm(0)


def now_karachi():
    return pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("s")


def fix_times(df):
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].dt.tz is not None:
            df[c] = df[c].dt.tz_localize(None)
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].astype("datetime64[us]")
    return df


def clean(df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == bool:
            continue
        if pd.api.types.is_integer_dtype(df[c]):
            df[c] = df[c].astype("int64")
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype("float64")
        elif pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = pd.to_datetime(df[c])
        elif df[c].dtype == object and df[c].map(lambda v: isinstance(v, bool)).all():
            df[c] = df[c].astype(bool)
        else:
            df[c] = df[c].astype(str)
    return fix_times(df)


def match_types(new, reference):
    new = new[[c for c in reference.columns if c in new.columns]].copy()
    for c in new.columns:
        if pd.api.types.is_integer_dtype(reference[c]):
            new[c] = new[c].round().astype(reference[c].dtype)
        elif pd.api.types.is_datetime64_any_dtype(reference[c]):
            new[c] = pd.to_datetime(new[c])
        else:
            new[c] = new[c].astype(reference[c].dtype)
    return new


def read_status():
    path = f"{BACKUP}/status.json"
    if os.path.exists(path):
        return json.load(open(path))
    return {"active_source": "hopsworks", "outages": []}


def write_status(status):
    os.makedirs(BACKUP, exist_ok=True)
    status["last_updated"] = str(now_karachi())
    json.dump(status, open(f"{BACKUP}/status.json", "w"), indent=2)


def set_source(source, reason=""):
    status = read_status()
    outages = status.get("outages", [])
    now = str(now_karachi())
    if source == "backup" and status.get("active_source") != "backup":
        outages.append({"start": now, "end": None, "reason": reason[:300]})
    if source == "hopsworks" and outages and outages[-1]["end"] is None:
        outages[-1]["end"] = now
    status["active_source"] = source
    status["outages"] = outages
    write_status(status)
    print("Active data source:", source)
    return status


def connect():
    try:
        import hopsworks
        project = limit(180, hopsworks.login, project=PROJECT, host=HOST, port=443,
                        api_key_value=os.environ["HOPSWORKS_KEY"])
        fs = project.get_feature_store()
        mr = project.get_model_registry()
        fg = fs.get_feature_group("weather_raw", version=1)
        cutoff = (now_karachi() - pd.Timedelta(days=1)).to_pydatetime()
        limit(300, lambda: fg.filter(fg.time >= cutoff).read())
        return fs, mr
    except Exception as e:
        print("Hopsworks not available, using backup storage:", str(e)[:300])
        return None, None


def connect_if_active():
    if read_status().get("active_source") == "backup":
        print("Hopsworks marked unavailable in this run, using backup storage")
        return None, None
    fs, mr = connect()
    if fs is None:
        set_source("backup", "Hopsworks login or read failed")
    return fs, mr


def read_backup(name, days=None):
    path = f"{BACKUP}/{name}.parquet"
    if not os.path.exists(path):
        return pd.DataFrame()
    df = fix_times(pd.read_parquet(path))
    if days and name in TABLES and len(df):
        col = TABLES[name][0]
        recent = df[df[col] >= now_karachi() - pd.Timedelta(days=days)]
        if len(recent):
            df = recent
    return df.reset_index(drop=True)


def read_hopsworks(name, fs, days=None, version=1):
    fg = fs.get_feature_group(name, version=version)
    df = pd.DataFrame()
    if days:
        col = TABLES[name][0]
        cutoff = (now_karachi() - pd.Timedelta(days=days)).to_pydatetime()
        df = limit(600, lambda: fg.filter(getattr(fg, col) >= cutoff).read())
    if not len(df):
        df = limit(600, fg.read)
    return fix_times(df).reset_index(drop=True)


def read_table(name, fs, days=None):
    if fs is not None:
        try:
            return read_hopsworks(name, fs, days)
        except Exception as e:
            print(f"Hopsworks read failed for {name}, using backup:", str(e)[:300])
    return read_backup(name, days)


def write_backup(name, df):
    os.makedirs(BACKUP, exist_ok=True)
    clean(df).to_parquet(f"{BACKUP}/{name}.parquet", index=False)


def add_to_backup(name, df):
    old = read_backup(name)
    both = pd.concat([clean(old), clean(df)], ignore_index=True) if len(old) else clean(df)
    both = both.drop_duplicates(TABLES[name][1], keep="last")
    both = both.sort_values(TABLES[name][0]).reset_index(drop=True)
    write_backup(name, both)


def insert_hopsworks(name, df, fs, desc=""):
    col, keys = TABLES[name]
    fg = fs.get_or_create_feature_group(name=name, version=1, description=desc,
                                        primary_key=keys, event_time=col)
    limit(1500, fg.insert, df, write_options={"wait_for_job": True})


def save_table(name, df, fs, desc=""):
    if df is None or not len(df):
        return True
    add_to_backup(name, df)
    print(f"saved {len(df)} rows -> {name} (backup)")
    if fs is None:
        return False
    try:
        insert_hopsworks(name, clean(df), fs, desc)
        print(f"saved {len(df)} rows -> {name} (Hopsworks)")
        return True
    except Exception as e:
        print(f"Hopsworks insert failed for {name}:", str(e)[:300])
        set_source("backup", f"Hopsworks insert failed for {name}")
        return False


def sync_to_hopsworks(fs):
    print("Hopsworks is back: copying rows saved during the outage")
    for name, (col, keys) in TABLES.items():
        backup = read_backup(name)
        if not len(backup):
            continue
        try:
            try:
                hops = read_hopsworks(name, fs)
            except Exception:
                hops = pd.DataFrame()
            missing = backup[backup[col] > hops[col].max()] if len(hops) else backup
            if not len(missing):
                print(f"{name}: nothing to sync")
                continue
            if len(hops):
                missing = match_types(missing, hops)
            insert_hopsworks(name, clean(missing), fs, "synced from backup")
            print(f"{name}: synced {len(missing)} rows")
        except Exception as e:
            print(f"{name}: sync failed:", str(e)[:300])
            return False
    return True


def model_folder(metric):
    return f"{BACKUP}/models/{metric}"


def save_model_backup(metric, folder, version, scores):
    dest = model_folder(metric)
    if os.path.abspath(folder) != os.path.abspath(dest):
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(folder, dest)
    info = json.load(open(f"{dest}/info.json"))
    info.update({"version": int(version), "val_rmse": float(scores["RMSE"]),
                 "val_mae": float(scores.get("MAE", 0)), "val_r2": float(scores.get("R2", 0)),
                 "saved_at": str(now_karachi())})
    json.dump(info, open(f"{dest}/info.json", "w"), indent=2)


def load_model_backup(metric):
    folder = model_folder(metric)
    if not os.path.exists(f"{folder}/info.json"):
        return None, None
    return folder, json.load(open(f"{folder}/info.json"))
