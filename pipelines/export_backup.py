import json
import pandas as pd
import storage
import feature_pipeline

TARGETS = ["temperature", "humidity", "wind_speed", "wind_direction", "precipitation",
           "precipitation_probability", "uv_index", "us_aqi"]


def export_tables(fs):
    for name in storage.TABLES:
        try:
            df = storage.read_hopsworks(name, fs)
            storage.write_backup(name, df)
            print(f"{name}: exported {len(df)} rows")
        except Exception as e:
            print(f"{name}: not exported ({str(e)[:200]})")
    try:
        df = storage.read_hopsworks("model_explanations", fs, version=2)
        storage.write_backup("model_explanations", df)
        print(f"model_explanations: exported {len(df)} rows")
    except Exception as e:
        print(f"model_explanations: not exported ({str(e)[:200]})")


def export_models(mr):
    for m in TARGETS:
        try:
            best = storage.limit(300, lambda: max(mr.get_models("weather_" + m), key=lambda v: v.version))
            path = storage.limit(600, best.download)
            scores = {"RMSE": best.training_metrics["rmse"], "MAE": best.training_metrics.get("mae", 0),
                      "R2": best.training_metrics.get("r2", 0)}
            storage.save_model_backup(m, path, best.version, scores)
            info = json.load(open(f"{storage.model_folder(m)}/info.json"))
            print(f"{m}: exported {info['model_type']} version {best.version}")
        except Exception as e:
            print(f"{m}: model not exported ({str(e)[:200]})")


def main():
    fs, mr = storage.connect()
    if fs is None:
        full = feature_pipeline.rebuild_history()
        storage.add_to_backup("weather_raw", full[["time"] + feature_pipeline.RAW_COLS + ["time_id"]])
        storage.add_to_backup("weather_features", full)
        print(f"Hopsworks not available: rebuilt {len(full)} hours from Open-Meteo")
        storage.set_source("backup", "Hopsworks frozen (free monthly budget used up)")
        return
    export_tables(fs)
    export_models(mr)
    storage.set_source("hopsworks")


if __name__ == "__main__":
    main()
