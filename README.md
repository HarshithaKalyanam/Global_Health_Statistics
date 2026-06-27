# Global Health Statistics — Mortality Rate Predictor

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
