# src/app.py
import os
import json
from pathlib import Path
from typing import List

from flask import Flask, request, jsonify
import joblib

from train import train_and_save, MODEL_PATH, META_PATH

app = Flask(__name__)

def load_or_train():
    """Load the model if present; otherwise train and save a new one."""
    if not MODEL_PATH.exists() or not META_PATH.exists():
        metrics, feature_names, target_names = train_and_save()
        app.logger.info("Trained new model with metrics: %s", metrics)
    else:
        app.logger.info("Found existing model at %s", MODEL_PATH)

    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    return model, meta

MODEL, META = load_or_train()

@app.get("/health")
def health():
    return {"status": "ok"}, 200

@app.get("/schema")
def schema():
    """Return input feature schema and model metadata."""
    return {
        "feature_names": META["feature_names"],
        "target_names": META["target_names"],
        "test_metrics": META["metrics"],
        "input_shape": [len(META["feature_names"])],
        "example": "POST /predict with JSON {\"data\": [[...30 numbers...], [...]]}",
    }, 200

def validate_payload(payload) -> List[List[float]]:
    if not isinstance(payload, dict) or "data" not in payload:
        raise ValueError("Payload must be a JSON object with a 'data' field.")
    data = payload["data"]
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("'data' must be a non-empty list of lists.")
    n_features = len(META["feature_names"])
    for row in data:
        if not isinstance(row, list) or len(row) != n_features:
            raise ValueError(
                f"Each row in 'data' must be a list of length {n_features}."
            )
        # Optional: light numeric validation
        for val in row:
            if not isinstance(val, (int, float)):
                raise ValueError("All feature values must be numbers.")
    return data

@app.post("/predict")
def predict():
    try:
        payload = request.get_json(force=True, silent=False)
        rows = validate_payload(payload)
        preds = MODEL.predict(rows)
        probs = None
        if hasattr(MODEL, "predict_proba"):
            probs = MODEL.predict_proba(rows).tolist()

        # map class indices to labels from metadata
        labels = [META["target_names"][int(i)] for i in preds]
        return jsonify({
            "predictions": labels,
            "predictions_index": preds.tolist(),
            "probabilities": probs,  # may be None if model lacks predict_proba
            "target_names": META["target_names"]
        }), 200
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        app.logger.exception("Unhandled exception during prediction")
        return jsonify({"error": "internal error"}), 500

if __name__ == "__main__":
    # 0.0.0.0 to allow external access when mapped, port 5000
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
