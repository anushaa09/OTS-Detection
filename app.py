"""
app.py
Flask REST API for the OTS Detection System.

Endpoints:
    GET  /api/recruits              → list all recruits + current risk
    GET  /api/recruit/<id>          → detailed recruit data + risk
    GET  /api/recruit/<id>/history  → weekly training load history
    POST /api/predict               → ad-hoc risk prediction from JSON body
    GET  /api/stats                 → cohort-level statistics
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import json
import os

from ots_model import load_model, predict_recruit, compute_risk_score, generate_recommendation
from feature_engineering import build_features

app = Flask(__name__, static_folder="static")
CORS(app)

# ── Load model & data once at startup ────────────────────────────────────────

MODEL = None
RAW_DF = None
FEAT_DF = None

def _bootstrap():
    global MODEL, RAW_DF, FEAT_DF

    # Generate data if missing
    if not os.path.exists("data/recruits_raw.csv"):
        from data_generator import generate_dataset
        RAW_DF = generate_dataset()
    else:
        RAW_DF = pd.read_csv("data/recruits_raw.csv")

    if not os.path.exists("data/features.csv"):
        from feature_engineering import save_features
        FEAT_DF = save_features(RAW_DF)
    else:
        FEAT_DF = pd.read_csv("data/features.csv")

    # Train model if missing
    if not os.path.exists("models/ots_classifier.pkl"):
        from ots_model import train
        MODEL = train("data/features.csv")
    else:
        MODEL = load_model()

    print("[API] Bootstrap complete.")


FEATURE_COLS = [
    "acwr", "load_spike",
    "perf_deviation_run", "perf_deviation_str",
    "recovery_score", "sleep_deficit",
    "hr_elevation", "wellness_drop",
    "monotony", "strain",
]


def _latest_features(recruit_id: int) -> dict | None:
    subset = FEAT_DF[FEAT_DF["recruit_id"] == recruit_id]
    if subset.empty:
        return None
    latest = subset.sort_values("day").iloc[-1]
    return latest[FEATURE_COLS].to_dict()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(".", "dashboard.html")


@app.route("/api/recruits")
def get_recruits():
    results = []
    ids = sorted(FEAT_DF["recruit_id"].unique())

    for rid in ids:
        feats = _latest_features(rid)
        if feats is None:
            continue
        pred  = predict_recruit(MODEL, feats)
        raw_r = RAW_DF[RAW_DF["recruit_id"] == rid]

        results.append({
            "recruit_id":   int(rid),
            "name":         f"Recruit {rid:03d}",
            "unit":         f"Platoon {(rid % 4) + 1}",
            "risk_level":   pred["level"],
            "risk_score":   pred["score"],
            "acwr":         round(feats["acwr"], 3),
            "recovery":     round(feats["recovery_score"], 1),
        })

    return jsonify(results)


@app.route("/api/recruit/<int:rid>")
def get_recruit(rid: int):
    feats = _latest_features(rid)
    if feats is None:
        return jsonify({"error": "Recruit not found"}), 404

    pred = predict_recruit(MODEL, feats)

    # Latest raw metrics
    raw_latest = (RAW_DF[RAW_DF["recruit_id"] == rid]
                  .sort_values("day").iloc[-1])

    return jsonify({
        "recruit_id":       rid,
        "name":             f"Recruit {rid:03d}",
        "unit":             f"Platoon {(rid % 4) + 1}",
        "risk_level":       pred["level"],
        "risk_score":       pred["score"],
        "probability":      pred["probability"],
        "recommendation":   pred["recommendation"],
        "features":         {k: round(v, 3) for k, v in feats.items()},
        "latest_metrics": {
            "run_time_min":   float(raw_latest["run_time_min"]),
            "strength_score": float(raw_latest["strength_score"]),
            "resting_hr":     float(raw_latest["resting_hr"]),
            "sleep_hours":    float(raw_latest["sleep_hours"]),
            "wellness_score": float(raw_latest["wellness_score"]),
        },
        "feature_importances": pred["feature_importances"],
    })


@app.route("/api/recruit/<int:rid>/history")
def get_history(rid: int):
    raw_r  = RAW_DF[RAW_DF["recruit_id"] == rid].sort_values("day")
    feat_r = FEAT_DF[FEAT_DF["recruit_id"] == rid].sort_values("day")

    if raw_r.empty:
        return jsonify({"error": "Recruit not found"}), 404

    # Weekly aggregates from raw
    weekly_raw = (raw_r.groupby("week")
                  .agg(training_load=("training_load","sum"),
                       run_time=("run_time_min","mean"),
                       strength=("strength_score","mean"))
                  .reset_index())

    # Latest ACWR per week from features
    weekly_feat = (feat_r.groupby("week")
                   .agg(acwr=("acwr","last"),
                        recovery=("recovery_score","last"),
                        risk_score=("ots_label","last"))  # proxy
                   .reset_index())

    merged = weekly_raw.merge(weekly_feat, on="week", how="left")

    return jsonify(merged.round(2).to_dict(orient="records"))


@app.route("/api/predict", methods=["POST"])
def predict():
    """Ad-hoc prediction from posted JSON feature values."""
    data = request.get_json(force=True)
    missing = [c for c in FEATURE_COLS if c not in data]
    if missing:
        return jsonify({"error": f"Missing features: {missing}"}), 400

    feature_dict = {c: float(data[c]) for c in FEATURE_COLS}
    result = predict_recruit(MODEL, feature_dict)
    return jsonify(result)


@app.route("/api/stats")
def stats():
    """Cohort-level risk distribution."""
    ids = sorted(FEAT_DF["recruit_id"].unique())
    counts = {"HIGH": 0, "MODERATE": 0, "LOW": 0}
    acwrs  = []

    for rid in ids:
        feats = _latest_features(rid)
        if feats is None:
            continue
        pred = predict_recruit(MODEL, feats)
        counts[pred["level"]] += 1
        acwrs.append(feats["acwr"])

    return jsonify({
        "total_recruits":  len(ids),
        "risk_counts":     counts,
        "avg_acwr":        round(float(np.mean(acwrs)), 3),
        "pct_at_risk":     round((counts["HIGH"] + counts["MODERATE"]) / max(len(ids), 1) * 100, 1),
    })


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _bootstrap()
    app.run(debug=True, host="0.0.0.0", port=5000)