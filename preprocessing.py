# preprocessing.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple

def preprocess(df: pd.DataFrame, label_col: str = None, return_objects: bool=False, fit_new: bool=False):
    """
    If fit_new==True: fit scaler & label encoder and return them inside preproc dict.
    preproc will contain:
      - scaler
      - label_encoder
      - feature_names (list of columns used as X)
    """
    df = df.copy()
    if label_col and label_col in df.columns:
        y = df[label_col].astype(str)
        X = df.drop(columns=[label_col])
    else:
        y = None
        X = df

    # Basic cleaning
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Convert object columns to category codes
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].astype(str)
            X[col] = pd.Categorical(X[col]).codes

    # Keep numeric columns and converted category columns
    feature_names = list(X.columns)

    scaler = None
    label_encoder = None
    if fit_new:
        scaler = StandardScaler()
        try:
            X_scaled = scaler.fit_transform(X)
        except Exception:
            # fallback: don't scale
            X_scaled = X.values
            scaler = None
        if y is not None:
            label_encoder = LabelEncoder()
            y_enc = label_encoder.fit_transform(y)
            y = y_enc
        else:
            y = None
        preproc = {"scaler": scaler, "label_encoder": label_encoder, "feature_names": feature_names}
        if return_objects:
            if scaler:
                X_df = pd.DataFrame(X_scaled, columns=feature_names)
            else:
                X_df = X
            return X_df, y, preproc
        else:
            return (pd.DataFrame(X_scaled, columns=feature_names) if scaler else X), y, preproc
    else:
        # Not fitting new: return X as-is
        return X, y, {"scaler": None, "label_encoder": None, "feature_names": feature_names}
