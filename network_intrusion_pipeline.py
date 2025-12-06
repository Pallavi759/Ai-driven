# network_intrusion_pipeline.py
"""
FINAL WORKING VERSION FOR CICIDS2017
- Correctly detects 'Label' column (as in your dataset)
- Handles preprocessing + feature alignment
- Saves feature_names to avoid missing-feature errors
- Supports RF, SVM, XGBoost
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import List, Tuple

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except:
    XGB_AVAILABLE = False


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
MODEL_DIR = "saved_models/network"
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
PREPROC_PATH = os.path.join(MODEL_DIR, "preprocessors.joblib")

os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------
def detect_label_column(df: pd.DataFrame):
    """Your dataset uses EXACT column name 'Label'."""
    if "Label" in df.columns:
        return "Label"
    return None


def read_csv_safely(path):
    """Ensures CSV loads even if encoding or headers vary."""
    try:
        df = pd.read_csv(path)
        return df
    except:
        df = pd.read_csv(path, header=None)
        df.columns = [f"col{i}" for i in range(df.shape[1])]
        return df


def fit_preprocessors(X: pd.DataFrame):
    """Fit scaler + return feature_names."""
    Xc = X.replace([np.inf,-np.inf], np.nan).fillna(0)

    for col in Xc.columns:
        if Xc[col].dtype == object:
            Xc[col] = pd.Categorical(Xc[col]).codes

    scaler = StandardScaler()
    scaler.fit(Xc)

    return {
        "scaler": scaler,
        "feature_names": list(X.columns),
        "label_encoder": None
    }


def apply_preprocessors(df: pd.DataFrame, preproc):
    """Ensure df matches training feature order."""
    dfc = df.copy()

    # Convert objects to category codes
    for col in dfc.columns:
        if dfc[col].dtype == object:
            dfc[col] = pd.Categorical(dfc[col]).codes

    # Align missing columns
    dfc = dfc.reindex(columns=preproc["feature_names"], fill_value=0)

    # Clean
    dfc = dfc.replace([np.inf,-np.inf], np.nan).fillna(0)

    return preproc["scaler"].transform(dfc)


def get_model(choice: str):
    choice = choice.upper()
    if choice == "RF":
        return RandomForestClassifier(n_estimators=150, n_jobs=-1)
    if choice == "SVM":
        return SVC(kernel="rbf", probability=True)
    if choice == "XGB":
        if not XGB_AVAILABLE:
            raise ValueError("XGBoost not installed.")
        return xgb.XGBClassifier(
            n_estimators=150,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            eval_metric="logloss"
        )
    raise ValueError(f"Unknown model: {choice}")


# ---------------------------------------------------------------------
# TRAINING PIPELINE
# ---------------------------------------------------------------------
def train_and_evaluate_model(model_choice="RF"):
    print("=== STARTING NETWORK TRAINING ===")

    DATA_DIR = "datasets/network_intrusion_logs"

    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError("datasets/network_intrusion_logs does not exist.")

    csv_files = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError("No CSV files found in network_intrusion_logs.")

    dfs = []

    for f in csv_files:
        df = read_csv_safely(f)
        label_col = detect_label_column(df)

        if label_col is None:
            print(f"⚠️ No 'Label' column in {f} — skipping.")
            continue

        dfs.append(df)

    if not dfs:
        raise ValueError("No usable datasets with 'Label' column found.")

    full_df = pd.concat(dfs, ignore_index=True)

    print(f"Loaded {len(full_df)} rows.")

    # TARGET
    y = full_df["Label"].astype(str)

    # FEATURES
    X = full_df.drop(columns=["Label"])

    # Remove constant columns (CICIDS has many)
    nunique = X.nunique()
    drop_cols = list(nunique[nunique <= 1].index)
    if drop_cols:
        X = X.drop(columns=drop_cols)

    # Fit preprocessors
    preproc = fit_preprocessors(X)

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    preproc["label_encoder"] = le

    # Split
    Xp = apply_preprocessors(X, preproc)

    X_train, X_test, y_train, y_test = train_test_split(
        Xp, y_enc, test_size=0.2, stratify=y_enc, random_state=42
    )

    # Train model
    model = get_model(model_choice)
    model.fit(X_train, y_train)

    # Evaluate
    acc = model.score(X_test, y_test)
    print(f"Accuracy = {acc:.4f}")

    # Save artifacts
    joblib.dump(model, MODEL_PATH)
    joblib.dump(preproc, PREPROC_PATH)

    print("Saved model + preprocessors.")
    print("=== TRAINING COMPLETE ===")

    return model, preproc


# ---------------------------------------------------------------------
# PREDICTION PIPELINE (CHUNKED)
# ---------------------------------------------------------------------
def load_saved_objects():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Train it first.")

    if not os.path.exists(PREPROC_PATH):
        raise FileNotFoundError("Preprocessor not found. Train model first.")

    return joblib.load(MODEL_PATH), joblib.load(PREPROC_PATH)


def predict_in_chunks(df: pd.DataFrame, chunk_size=50000, saved_dir=None):
    model, preproc = load_saved_objects()

    preds = []
    confs = []

    # remove label if present
    if "Label" in df.columns:
        df = df.drop(columns=["Label"])

    for start in range(0, len(df), chunk_size):
        chunk = df.iloc[start:start+chunk_size]
        Xc = apply_preprocessors(chunk, preproc)

        yhat = model.predict(Xc)

        # decode
        yhat_decoded = preproc["label_encoder"].inverse_transform(yhat)

        # confidences
        if hasattr(model, "predict_proba"):
            p = model.predict_proba(Xc)
            conf = p.max(axis=1)
        else:
            conf = [None] * len(yhat)

        preds.extend(list(yhat_decoded))
        confs.extend(list(conf))

    return preds, confs
