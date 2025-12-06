# model.py
"""
Memory-Safe ML Training Module
Supports:
 - Random Forest (safe mode)
 - SVM
 - XGBoost
Designed to prevent MemoryError on Windows/8–16 GB RAM systems.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

try:
    from xgboost import XGBClassifier
except:
    XGBClassifier = None


# ================================================================
# MODEL SELECTION
# ================================================================
def get_model(model_choice):
    mc = str(model_choice).upper().strip()

    # ------------------------------------------------------------
    # RANDOM FOREST — MEMORY SAFE VERSION
    # ------------------------------------------------------------
    if mc in ["1", "RF"]:
        print("✔ Using Random Forest (Memory-Safe Mode)")
        return RandomForestClassifier(
            n_estimators=40,      # Lower → safe
            max_depth=12,        # Lower → safe
            n_jobs=1,            # Prevents parallel memory explosion
            random_state=42
        )

    # ------------------------------------------------------------
    # SVM
    # ------------------------------------------------------------
    if mc in ["2", "SVM"]:
        print("✔ Using SVM")
        return SVC(
            kernel="rbf",
            C=2.0,
            gamma="scale",
            probability=True
        )

    # ------------------------------------------------------------
    # XGBOOST — ALREADY BEST FOR LOW MEMORY
    # ------------------------------------------------------------
    if mc in ["3", "XGB"]:
        if XGBClassifier is None:
            raise ImportError("❌ Install XGBoost: pip install xgboost")

        print("✔ Using XGBoost (Memory-Optimized)")
        return XGBClassifier(
            n_estimators=120,
            learning_rate=0.1,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            tree_method="hist",   # MINIMUM RAM USAGE
            random_state=42
        )

    raise ValueError(f"Unknown model choice: {model_choice}")


# ================================================================
# TRAINING PIPELINE
# ================================================================
def train_model(X, y, model_choice):
    X = np.array(X)
    y = np.array(y)

    # Handle rare classes
    unique, counts = np.unique(y, return_counts=True)
    strat = None if any(c < 2 for c in counts) else y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=strat
    )

    model = get_model(model_choice)

    print("✔ Training model (memory-safe)…")
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print(f"✔ Training Complete | Accuracy = {acc:.4f}")

    return model, X_test, y_test
