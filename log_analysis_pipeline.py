
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

MODEL_DIR = "saved_models/logs"
MODEL_PATH = os.path.join(MODEL_DIR, "anomaly_model.joblib")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_names.joblib")

def train_log_model(max_rows=200000):
    dataset_dir = "datasets/system_logs"
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError("No datasets/logs directory found.")
    csvs = [os.path.join(dataset_dir, f) for f in os.listdir(dataset_dir) if f.lower().endswith(".csv")]
    if not csvs:
        raise FileNotFoundError("No CSV training files in datasets/logs.")
    dfs = []
    for f in csvs:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except:
            continue
    if not dfs:
        raise ValueError("No log CSVs loaded for training.")
    full_df = pd.concat(dfs, ignore_index=True)
    if len(full_df) > max_rows:
        full_df = full_df.sample(n=max_rows, random_state=42)
    # Only numeric columns for anomaly detection
    X = full_df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).fillna(0)
    feature_names = list(X.columns)
    if len(feature_names) == 0:
        raise ValueError("No numeric features found in logs for anomaly detection.")
    model = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
    model.fit(X)
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(feature_names, FEATURES_PATH)
    print("✅ Log anomaly model trained and saved.")

def load_log_objects(saved_dir=MODEL_DIR):
    if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURES_PATH):
        raise FileNotFoundError("Log anomaly model not found.")
    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    return model, feature_names

def predict_logs(df: pd.DataFrame, chunk_size: int = 50000, saved_dir: str = MODEL_DIR):
    model, feature_names = load_log_objects(saved_dir)
    preds = []
    scores = []
    for start in range(0, len(df), chunk_size):
        end = min(start + chunk_size, len(df))
        chunk = df.iloc[start:end]
        X = chunk.reindex(columns=feature_names, fill_value=0)
        X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).fillna(0)
        if X.shape[1] == 0:
            # no numeric columns
            preds.extend(["Unknown"] * len(chunk))
            scores.extend([None] * len(chunk))
            continue
        label = model.predict(X)  # -1 anomaly, 1 normal
        sc = -model.score_samples(X)
        for l, s in zip(label, sc):
            preds.append("Anomaly" if l == -1 else "Normal")
            scores.append(float(s))
    return preds, scores
