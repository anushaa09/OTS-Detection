"""
ots_model.py
Trains an XGBoost classifier to detect OTS risk from engineered features.
Outputs: models/ots_classifier.pkl  +  results/evaluation_report.txt
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score, precision_score, recall_score
)
from xgboost import XGBClassifier

os.makedirs("models",  exist_ok=True)
os.makedirs("results", exist_ok=True)

FEATURE_COLS = [
    "acwr", "load_spike",
    "perf_deviation_run", "perf_deviation_str",
    "recovery_score", "sleep_deficit",
    "hr_elevation", "wellness_drop",
    "monotony", "strain",
]

LABEL_COL   = "ots_label"
GROUP_COL   = "recruit_id"       # keep one recruit in one fold only


# ── Risk scoring ──────────────────────────────────────────────────────────────

def compute_risk_score(proba: float) -> dict:
    """Convert raw OTS probability → named risk tier + score 0–100."""
    score = round(proba * 100, 1)
    if proba >= 0.65:
        level = "HIGH"
    elif proba >= 0.35:
        level = "MODERATE"
    else:
        level = "LOW"
    return {"score": score, "level": level, "probability": round(proba, 4)}


def generate_recommendation(risk_level: str, features: dict) -> str:
    acwr  = features.get("acwr", 1.0)
    rec   = features.get("recovery_score", 80)
    sleep = features.get("sleep_deficit", 0)

    if risk_level == "HIGH":
        msg = (
            f"IMMEDIATE ACTION — ACWR={acwr:.2f} is critically elevated. "
            f"Reduce training load by 35–40% for 5 days. "
            f"Recovery score is {rec:.0f}/100 — enforce 2 full rest days. "
        )
        if sleep > 1:
            msg += f"Sleep deficit of {sleep:.1f} hr detected; enforce lights-out protocol."
        msg += " Refer recruit to medical officer within 24 hrs."
    elif risk_level == "MODERATE":
        msg = (
            f"CAUTION — ACWR={acwr:.2f} approaching overreach zone. "
            f"Reduce intensity by 15–20% this week. "
            f"Monitor recovery score (currently {rec:.0f}/100) daily. "
            "Re-assess after 5 days; escalate if no improvement."
        )
    else:
        msg = (
            f"No intervention required. ACWR={acwr:.2f} is within safe range. "
            f"Recovery score {rec:.0f}/100 — recruit adapting well. "
            "Continue current periodisation; consider +5% load next week."
        )
    return msg


# ── Training pipeline ─────────────────────────────────────────────────────────

def train(feat_path: str = "data/features.csv") -> Pipeline:
    df = pd.read_csv(feat_path)

    X      = df[FEATURE_COLS].values
    y      = df[LABEL_COL].values
    groups = df[GROUP_COL].values

    # ── Model ─────────────────────────────────────────────────────────────
    xgb = XGBClassifier(
        n_estimators     = 300,
        max_depth        = 5,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        scale_pos_weight = (y == 0).sum() / max((y == 1).sum(), 1),
        use_label_encoder= False,
        eval_metric      = "logloss",
        random_state     = 42,
        n_jobs           = -1,
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    xgb),
    ])

    # ── Group-aware cross validation (no recruit leakage) ─────────────────
    cv = StratifiedGroupKFold(n_splits=5)
    y_pred_proba = cross_val_predict(
        pipe, X, y, groups=groups, cv=cv, method="predict_proba"
    )[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

    # ── Metrics ───────────────────────────────────────────────────────────
    report = classification_report(y, y_pred, target_names=["Normal","OTS"])
    auc    = roc_auc_score(y, y_pred_proba)
    f1     = f1_score(y, y_pred)
    prec   = precision_score(y, y_pred)
    rec_s  = recall_score(y, y_pred)

    print("\n===== OTS Model Evaluation (5-Fold Group CV) =====")
    print(report)
    print(f"ROC-AUC : {auc:.4f}")
    print(f"F1      : {f1:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall  : {rec_s:.4f}")

    with open("results/evaluation_report.txt", "w") as fh:
        fh.write("OTS DETECTION SYSTEM — MODEL EVALUATION\n")
        fh.write("=" * 45 + "\n\n")
        fh.write(report + "\n")
        fh.write(f"ROC-AUC : {auc:.4f}\n")
        fh.write(f"F1      : {f1:.4f}\n")
        fh.write(f"Precision: {prec:.4f}\n")
        fh.write(f"Recall  : {rec_s:.4f}\n")

    # ── Confusion matrix plot ──────────────────────────────────────────────
    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal","OTS"], yticklabels=["Normal","OTS"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — OTS Classifier")
    fig.tight_layout()
    fig.savefig("results/confusion_matrix.png", dpi=150)
    plt.close()
    print("[Model] Confusion matrix saved → results/confusion_matrix.png")

    # ── Feature importance plot ────────────────────────────────────────────
    pipe.fit(X, y)                         # final fit on all data
    importances = pipe.named_steps["clf"].feature_importances_
    fi_df = pd.DataFrame({"feature": FEATURE_COLS, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=True)

    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.barh(fi_df["feature"], fi_df["importance"], color="#378ADD")
    ax2.set_xlabel("Feature Importance")
    ax2.set_title("XGBoost Feature Importances")
    fig2.tight_layout()
    fig2.savefig("results/feature_importance.png", dpi=150)
    plt.close()
    print("[Model] Feature importance saved → results/feature_importance.png")

    # ── Persist pipeline ───────────────────────────────────────────────────
    joblib.dump(pipe, "models/ots_classifier.pkl")
    print("[Model] Pipeline saved → models/ots_classifier.pkl")

    # Save feature columns for inference
    meta = {"feature_cols": FEATURE_COLS}
    with open("models/model_meta.json", "w") as fh:
        json.dump(meta, fh)

    return pipe


def load_model(path: str = "models/ots_classifier.pkl") -> Pipeline:
    return joblib.load(path)


def predict_recruit(model: Pipeline, feature_dict: dict) -> dict:
    """Single recruit inference. feature_dict keys = FEATURE_COLS."""
    X = np.array([[feature_dict[c] for c in FEATURE_COLS]])
    proba = model.predict_proba(X)[0, 1]
    risk  = compute_risk_score(proba)
    risk["recommendation"] = generate_recommendation(
        risk["level"], feature_dict)
    risk["feature_importances"] = dict(zip(
        FEATURE_COLS,
        model.named_steps["clf"].feature_importances_.tolist()
    ))
    return risk


if __name__ == "__main__":
    from data_generator   import generate_dataset
    from feature_engineering import save_features

    raw  = generate_dataset()
    feat = save_features(raw)
    train()