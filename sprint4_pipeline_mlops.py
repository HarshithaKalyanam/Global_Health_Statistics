# ============================================================
# SPRINT 4: ML PIPELINE & MLOps COMPONENTS
# File: src/pipeline.py
# ============================================================

import numpy as np
import pandas as pd
import joblib
import json
import logging
from datetime import datetime
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

logging.basicConfig(
    filename="pipeline_logs.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# STEP 1: FULL ML PIPELINE (Preprocessing + Model)
# ─────────────────────────────────────────────
def build_pipeline(best_params: dict) -> Pipeline:
    """
    Build a scikit-learn Pipeline combining:
    - StandardScaler (preprocessing)
    - RandomForestRegressor (model)

    Args:
        best_params: dict of hyperparameters from Sprint 3 tuning

    Returns:
        sklearn Pipeline object
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model',  RandomForestRegressor(**best_params, random_state=42, n_jobs=-1))
    ])
    return pipeline


def train_pipeline(pipeline: Pipeline, X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    """Fit the pipeline on training data."""
    logger.info(f"Training pipeline on {X_train.shape[0]:,} samples...")
    pipeline.fit(X_train, y_train)
    logger.info("Pipeline training complete.")
    return pipeline


def predict_pipeline(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """Run inference through the pipeline."""
    preds = pipeline.predict(X)
    preds = np.clip(preds, 0, 100)
    return preds


# ─────────────────────────────────────────────
# STEP 2: SAVE / LOAD PIPELINE
# ─────────────────────────────────────────────
def save_pipeline(pipeline: Pipeline, path: str = "models/full_pipeline.pkl"):
    """Serialize the complete pipeline."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info(f"Pipeline saved to {path}")
    print(f"✅ Pipeline saved: {path}")


def load_pipeline(path: str = "models/full_pipeline.pkl") -> Pipeline:
    """Load a serialized pipeline."""
    pipeline = joblib.load(path)
    logger.info(f"Pipeline loaded from {path}")
    return pipeline


# ─────────────────────────────────────────────
# STEP 3: MLOps — EXPERIMENT TRACKING
# ─────────────────────────────────────────────
class ExperimentTracker:
    """
    Lightweight experiment tracker (no external library needed).
    Logs model name, params, and metrics to a JSON file.
    """

    def __init__(self, log_file: str = "experiments.json"):
        self.log_file = log_file
        self.experiments = self._load()

    def _load(self):
        try:
            with open(self.log_file, "r") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def log(self, model_name: str, params: dict, metrics: dict, notes: str = ""):
        entry = {
            "timestamp" : datetime.now().isoformat(),
            "model"     : model_name,
            "params"    : params,
            "metrics"   : metrics,
            "notes"     : notes
        }
        self.experiments.append(entry)
        self._save()
        print(f"✅ Experiment logged: {model_name} | Metrics: {metrics}")
        logger.info(f"Experiment: {model_name} | {metrics}")

    def _save(self):
        with open(self.log_file, "w") as f:
            json.dump(self.experiments, f, indent=2)

    def summary(self) -> pd.DataFrame:
        rows = []
        for exp in self.experiments:
            row = {
                "timestamp" : exp["timestamp"],
                "model"     : exp["model"],
                "notes"     : exp.get("notes", "")
            }
            row.update(exp.get("metrics", {}))
            rows.append(row)
        return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# STEP 4: MLOps — PREDICTION LOGGER
# ─────────────────────────────────────────────
class PredictionLogger:
    """Logs individual prediction requests for monitoring."""

    def __init__(self, log_file: str = "prediction_history.csv"):
        self.log_file = log_file

    def log(self, input_data: dict, prediction: float):
        entry = {
            "timestamp"   : datetime.now().isoformat(),
            "prediction"  : round(float(prediction), 4),
            **{k: v for k, v in input_data.items() if not isinstance(v, np.ndarray)}
        }
        df = pd.DataFrame([entry])
        mode = "a" if pd.io.common.file_exists(self.log_file) else "w"
        df.to_csv(self.log_file, mode=mode, header=(mode == "w"), index=False)
        logger.info(f"Prediction logged: {prediction:.4f}")


# ─────────────────────────────────────────────
# STEP 5: MODEL DRIFT MONITOR
# ─────────────────────────────────────────────
class DriftMonitor:
    """
    Simple statistical drift monitor.
    Compares current prediction distribution against reference window.
    """

    def __init__(self, reference_preds: np.ndarray):
        self.ref_mean = float(np.mean(reference_preds))
        self.ref_std  = float(np.std(reference_preds))
        print(f"   Drift Monitor initialized. Ref mean={self.ref_mean:.3f}, std={self.ref_std:.3f}")

    def check(self, new_preds: np.ndarray, threshold: float = 2.0) -> dict:
        """Z-score based drift detection."""
        curr_mean = float(np.mean(new_preds))
        z_score   = abs(curr_mean - self.ref_mean) / (self.ref_std + 1e-9)
        drift_detected = z_score > threshold

        result = {
            "ref_mean"      : round(self.ref_mean, 4),
            "current_mean"  : round(curr_mean, 4),
            "z_score"       : round(z_score, 4),
            "drift_detected": drift_detected
        }

        if drift_detected:
            logger.warning(f"⚠️ DRIFT DETECTED | z-score={z_score:.3f} | curr_mean={curr_mean:.3f}")
            print(f"⚠️  Drift detected! z-score={z_score:.3f}")
        else:
            print(f"✅ No significant drift. z-score={z_score:.3f}")

        return result


# ─────────────────────────────────────────────
# STEP 6: PROJECT STRUCTURE SETUP
# ─────────────────────────────────────────────
def setup_project_structure():
    """Create the standard ML project folder layout."""
    import os
    dirs = [
        "data/raw", "data/processed",
        "notebooks",
        "src",
        "models",
        "app",
        "logs",
        "reports"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

    readme = """# Global Health Statistics — Mortality Rate Predictor

## Problem Statement
Predict disease mortality rates from global health indicators across 1M records.

## Approach
- **Sprint 1**: Data Understanding & Preprocessing (EDA, encoding, scaling)
- **Sprint 2**: Baseline model comparison (LR, DT, RF, GradBoost)
- **Sprint 3**: Feature engineering + hyperparameter tuning (RandomizedSearchCV)
- **Sprint 4**: Streamlit deployment + MLOps (logging, drift monitoring)

## Results
| Model | Test R² | MAE | RMSE |
|-------|---------|-----|------|
| Linear Regression | ~0.xx | ~x.xx | ~x.xx |
| Decision Tree     | ~0.xx | ~x.xx | ~x.xx |
| Random Forest     | ~0.xx | ~x.xx | ~x.xx |
| Gradient Boosting | ~0.xx | ~x.xx | ~x.xx |
| **Final (Tuned RF)** | **~0.xx** | **~x.xx** | **~x.xx** |

*(Fill in actual values after running Sprint 2 & 3)*

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Sprint 1 (Preprocessing)
```bash
python sprint1_data_preprocessing.py
```

### 3. Run Sprint 2 (Model Building)
```bash
python sprint2_model_building.py
```

### 4. Run Sprint 3 (Optimization)
```bash
python sprint3_optimization.py
```

### 5. Launch Streamlit App
```bash
streamlit run sprint4_app.py
```

## Project Structure
```
project/
├── data/
│   ├── raw/           ← Original CSV
│   └── processed/     ← Cleaned arrays (.npy)
├── notebooks/         ← Jupyter exploration notebooks
├── src/
│   ├── pipeline.py    ← ML Pipeline + MLOps utilities
│   └── sprint*.py     ← Sprint scripts
├── models/
│   ├── final_model.pkl
│   ├── scaler.pkl
│   └── full_pipeline.pkl
├── app/
│   └── sprint4_app.py
├── logs/
│   └── prediction_logs.log
├── requirements.txt
└── README.md
```

## Author
Innomatics Research Labs — ML Project Framework
"""
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(readme)

    requirements = """pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
streamlit>=1.28.0
joblib>=1.3.0
"""
    with open("requirements.txt", "w", encoding="utf-8") as f:
        f.write(requirements)

    print("✅ Project structure created!")
    print("✅ README.md written")
    print("✅ requirements.txt written")


# ─────────────────────────────────────────────
# DEMO: Run Pipeline if executed directly
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("SPRINT 4: Pipeline Build + MLOps Demo")
    print("=" * 60)

    # Setup project structure
    print("\n--- Setting up project structure ---")
    setup_project_structure()

    # Load data
    print("\n--- Loading preprocessed data ---")
    X_train      = np.load("X_train.npy")
    X_test       = np.load("X_test.npy")
    y_train      = np.load("y_train.npy")
    y_test       = np.load("y_test.npy")
    final_feats  = joblib.load("final_features.pkl")
    feature_names = joblib.load("feature_names.pkl")

    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")

    # Get indices for selected features
    feat_idx = [list(feature_names).index(f) for f in final_feats if f in feature_names]
    X_train_sel = X_train[:, feat_idx]
    X_test_sel  = X_test[:, feat_idx]

    # Best params (hardcode fallback; normally loaded from Sprint 3)
    try:
        best_params_saved = joblib.load("best_params.pkl")
    except Exception:
        best_params_saved = {
            'n_estimators': 200, 'max_depth': 12,
            'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 'sqrt'
        }

    # Build & train pipeline
    print("\n--- Building & training full pipeline ---")
    pipe = build_pipeline(best_params_saved)
    pipe = train_pipeline(pipe, X_train_sel, y_train)
    save_pipeline(pipe, "models/full_pipeline.pkl")

    # Predict
    preds = predict_pipeline(pipe, X_test_sel)

    # Experiment Tracking
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    metrics = {
        "r2"  : round(r2_score(y_test, preds), 4),
        "mae" : round(mean_absolute_error(y_test, preds), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4)
    }

    tracker = ExperimentTracker("experiments.json")
    tracker.log(
        model_name="Final_RF_Pipeline",
        params=best_params_saved,
        metrics=metrics,
        notes="Sprint 4 — Full pipeline, selected features"
    )
    print("\nExperiment Summary:")
    print(tracker.summary())

    # Prediction Logger demo
    pred_logger = PredictionLogger("prediction_history.csv")
    pred_logger.log({"healthcare_access": 65.0, "doctors_per_1000": 2.5}, preds[0])

    # Drift Monitor demo
    print("\n--- Drift Monitor ---")
    ref_preds    = preds[:5000]
    monitor      = DriftMonitor(ref_preds)
    new_preds    = preds[5000:10000]
    drift_result = monitor.check(new_preds)
    print(f"Drift result: {drift_result}")

    # Final summary
    print("\n" + "=" * 60)
    print("✅ SPRINT 4 COMPLETE — Deliverables Summary")
    print("=" * 60)
    print(f"""
  ✔ ML Pipeline built    : Scaler → RandomForest (combined)
  ✔ Pipeline saved       : models/full_pipeline.pkl
  ✔ Streamlit App        : sprint4_app.py (run: streamlit run sprint4_app.py)
  ✔ Experiment Tracking  : experiments.json
  ✔ Prediction Logging   : prediction_history.csv + pipeline_logs.log
  ✔ Drift Monitoring     : DriftMonitor class (z-score based)
  ✔ Project Structure    : README.md + requirements.txt created
  ✔ Test R²              : {metrics['r2']}
  ✔ Test MAE             : {metrics['mae']}
  ✔ Test RMSE            : {metrics['rmse']}
""")
