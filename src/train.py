# src/train.py
from pathlib import Path
import json
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

MODEL_DIR = Path("/app/model")
MODEL_PATH = MODEL_DIR / "bc_model.joblib"
META_PATH = MODEL_DIR / "bc_metadata.json"

def train_and_save():
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = list(data.feature_names)
    target_names = list(data.target_names)  # ['malignant', 'benign']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Simple, fast, strong baseline for tabular data
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=200, solver="liblinear")),
        ]
    )
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)

    meta = {
        "feature_names": feature_names,
        "target_names": target_names,
        "metrics": metrics,
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    return metrics, feature_names, target_names

if __name__ == "__main__":
    metrics, _, _ = train_and_save()
    print("Model trained and saved to:", MODEL_PATH)
    print("Metrics:", metrics)
