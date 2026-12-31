import os, json, shutil, logging, joblib
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import storage

TARGETS = ["temperature", "humidity", "wind_speed", "wind_direction", "precipitation",
           "precipitation_probability", "uv_index", "us_aqi"]
L = 24


def score(y, p):
    return {"RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 3),
            "MAE": round(float(mean_absolute_error(y, p)), 3),
            "R2": round(float(r2_score(y, p)), 3)}


def load_data(fs):
    df = storage.read_table("weather_features", fs)
    df = df.sort_values("time").reset_index(drop=True)
    for m in TARGETS:
        df[m + "_target"] = df[m].shift(-24)
    data = df.dropna(subset=[m + "_target" for m in TARGETS]).reset_index(drop=True)
    X = [c for c in data.columns if c not in ["time", "time_id"] + [m + "_target" for m in TARGETS]]
    return data, X


def make_sequences(data, X, mean, std):
    Xs = ((data[X] - mean) / std).values.astype("float32")
    return np.stack([Xs[i - L + 1:i + 1] for i in range(L - 1, len(data))])


def train_all(data, X, split):
    train, val = data.iloc[:split], data.iloc[split:]
    tcols = [m + "_target" for m in TARGETS]
    change = train[tcols].values - train[TARGETS].values
    preds, models = {}, {}

    preds["Baseline"] = val[TARGETS].values

    models["Ridge"] = Ridge(alpha=1.0).fit(train[X], change)
    models["RandomForest"] = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=5,
                                                   n_jobs=-1, random_state=42).fit(train[X], change)
    for name in ["Ridge", "RandomForest"]:
        preds[name] = val[TARGETS].values + models[name].predict(val[X])

    from prophet import Prophet
    logging.getLogger("cmdstanpy").disabled = True
    models["Prophet"], prophet_pred = {}, []
    for m in TARGETS:
        def prep(d):
            return pd.DataFrame({"ds": d["time"] + pd.Timedelta(hours=24),
                                 "y": d[m + "_target"].values, "now": d[m].values})
        p = Prophet(growth="flat", daily_seasonality=True, weekly_seasonality=False, yearly_seasonality=False)
        p.add_regressor("now")
        p.fit(prep(train))
        models["Prophet"][m] = p
        prophet_pred.append(p.predict(prep(val)[["ds", "now"]])["yhat"].values)
    preds["Prophet"] = np.column_stack(prophet_pred)

    import tensorflow as tf
    tf.random.set_seed(42)
    mean, std = train[X].mean(), train[X].std().replace(0, 1)
    D = data[tcols].values - data[TARGETS].values
    dmean, dstd = D[:split].mean(0), D[:split].std(0)
    dstd[dstd == 0] = 1
    seq = make_sequences(data, X, mean, std)
    y = ((D - dmean) / dstd)[L - 1:].astype("float32")
    cut = split - (L - 1)
    lstm = tf.keras.Sequential([tf.keras.layers.Input((L, len(X))), tf.keras.layers.LSTM(32),
                                tf.keras.layers.Dense(len(TARGETS))])
    lstm.compile(optimizer="adam", loss="mse")
    lstm.fit(seq[:cut], y[:cut], epochs=10, batch_size=64, validation_split=0.1, verbose=0,
             callbacks=[tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])
    preds["LSTM"] = val[TARGETS].values + lstm.predict(seq[cut:], verbose=0) * dstd + dmean
    models["LSTM"] = (lstm, {"mean": mean, "std": std, "dmean": dmean, "dstd": dstd, "L": L})
    return preds, models


def current_model(mr, m):
    if mr is not None:
        try:
            best = storage.limit(300, lambda: max(mr.get_models("weather_" + m), key=lambda v: v.version))
            return storage.limit(600, best.download), int(best.version)
        except Exception as e:
            print(f"{m}: Model Registry not available, using backup model ({str(e)[:150]})")
    path, info = storage.load_model_backup(m)
    if path is None:
        return None, 0
    return path, int(info.get("version", 0))


def current_model_rmse(mr, m, data, X, split):
    path, _ = current_model(mr, m)
    if path is None:
        return None, None
    info = json.load(open(f"{path}/info.json"))
    kind, feats, i = info["model_type"], info["features"], info["target_index"]
    val = data.iloc[split:]
    now = val[m].values
    try:
        if kind == "Baseline":
            pred = now
        elif kind in ("Ridge", "RandomForest"):
            pred = now + joblib.load(f"{path}/model.pkl").predict(val[feats])[:, i]
        elif kind == "Prophet":
            p = joblib.load(f"{path}/model.pkl")
            pred = p.predict(pd.DataFrame({"ds": val["time"] + pd.Timedelta(hours=24), "now": now}))["yhat"].values
        else:
            import tensorflow as tf
            lstm = tf.keras.models.load_model(f"{path}/lstm.keras")
            sc = joblib.load(f"{path}/scaler.pkl")
            seq = make_sequences(data, feats, sc["mean"], sc["std"])[split - (L - 1):]
            pred = now + lstm.predict(seq, verbose=0)[:, i] * sc["dstd"][i] + sc["dmean"][i]
    except Exception as e:
        print(f"{m}: could not re-score current model ({e})")
        return kind, None
    return kind, score(val[m + "_target"], pred)["RMSE"]


def save_model(mr, m, kind, models, X, scores):
    folder = f"models/{m}"
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    if kind in ("Ridge", "RandomForest"):
        joblib.dump(models[kind], f"{folder}/model.pkl")
    elif kind == "Prophet":
        joblib.dump(models["Prophet"][m], f"{folder}/model.pkl")
    elif kind == "LSTM":
        models["LSTM"][0].save(f"{folder}/lstm.keras")
        joblib.dump(models["LSTM"][1], f"{folder}/scaler.pkl")
    json.dump({"metric": m, "model_type": kind, "features": X, "targets": TARGETS,
               "target_index": TARGETS.index(m), "predicts": "24h change added to current value"},
              open(f"{folder}/info.json", "w"))
    _, old_version = current_model(None, m)
    version = old_version + 1
    if mr is not None:
        try:
            model = mr.python.create_model(name="weather_" + m,
                                           metrics={"rmse": scores["RMSE"], "mae": scores["MAE"], "r2": scores["R2"]},
                                           description=f"{kind} for {m}, 24h-ahead forecast")
            storage.limit(900, model.save, folder)
            version = max(version, int(model.version))
        except Exception as e:
            print(f"{m}: could not save to Model Registry, saved to backup only ({str(e)[:150]})")
    storage.save_model_backup(m, folder, version, scores)


def main():
    fs, mr = storage.connect_if_active()

    data, X = load_data(fs)
    split = int(len(data) * 0.8)
    val = data.iloc[split:]
    print(f"Train {split} rows, validation {len(val)} rows ({val['time'].min()} -> {val['time'].max()})")

    preds, models = train_all(data, X, split)

    rows = []
    for name, p in preds.items():
        for i, m in enumerate(TARGETS):
            rows.append({"metric": m, "model": name, **score(val[m + "_target"], p[:, i])})
    res = pd.DataFrame(rows)
    print(res.pivot(index="metric", columns="model", values="RMSE"))

    for m in TARGETS:
        r = res[res.metric == m]
        base = r[r.model == "Baseline"].iloc[0]
        ok = r[(r.model != "Baseline") & (r.RMSE < base.RMSE) & (r.MAE < base.MAE) & (r.R2 > base.R2)]
        best = ok.sort_values("RMSE").iloc[0] if len(ok) else base
        kind, new_scores = best.model, {"RMSE": best.RMSE, "MAE": best.MAE, "R2": best.R2}

        current_kind, current_rmse = current_model_rmse(mr, m, data, X, split)
        if current_rmse is not None and new_scores["RMSE"] >= current_rmse:
            print(f"{m:26} keep {current_kind} (RMSE {current_rmse} on today's validation; new {kind} {new_scores['RMSE']})")
            continue
        save_model(mr, m, kind, models, X, new_scores)
        print(f"{m:26} registered {kind} (RMSE {new_scores['RMSE']}; previous {current_kind} {current_rmse})")


if __name__ == "__main__":
    main()
