# ============================================================
# SPRINT 2: MODEL BUILDING & EVALUATION
# Dataset: Global Health Statistics
# Target : mortality_rate_% (Regression)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)

# ─────────────────────────────────────────────
# STEP 1: LOAD PREPROCESSED DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("Loading Preprocessed Data from Sprint 1")
print("=" * 60)

X_train = np.load("X_train.npy")
X_test  = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test  = np.load("y_test.npy")

print(f"✅ X_train : {X_train.shape}")
print(f"✅ X_test  : {X_test.shape}")
print(f"✅ y_train : {y_train.shape}")
print(f"✅ y_test  : {y_test.shape}")

# ─────────────────────────────────────────────
# HELPER: Evaluation Function
# ─────────────────────────────────────────────
def evaluate_model(name, model, X_tr, y_tr, X_te, y_te):
    """Train model and return metrics dict."""
    model.fit(X_tr, y_tr)

    y_pred_train = model.predict(X_tr)
    y_pred_test  = model.predict(X_te)

    train_r2   = r2_score(y_tr, y_pred_train)
    test_r2    = r2_score(y_te, y_pred_test)
    test_mae   = mean_absolute_error(y_te, y_pred_test)
    test_rmse  = np.sqrt(mean_squared_error(y_te, y_pred_test))
    overfit    = "Yes" if (train_r2 - test_r2) > 0.05 else "No"

    result = {
        "Model"      : name,
        "Train R²"   : round(train_r2, 4),
        "Test R²"    : round(test_r2, 4),
        "MAE"        : round(test_mae, 4),
        "RMSE"       : round(test_rmse, 4),
        "Overfitting": overfit,
        "y_pred"     : y_pred_test,
        "model_obj"  : model
    }

    print(f"\n  [{name}]")
    print(f"   Train R²   : {train_r2:.4f}")
    print(f"   Test  R²   : {test_r2:.4f}")
    print(f"   MAE        : {test_mae:.4f}")
    print(f"   RMSE       : {test_rmse:.4f}")
    print(f"   Overfitting: {overfit}")

    return result

# ─────────────────────────────────────────────
# STEP 2: BASELINE MODEL – Linear Regression
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 1 & 2: Baseline + Multiple Model Training")
print("=" * 60)

results = []

# 1. Baseline: Linear Regression
lr_result = evaluate_model(
    "Linear Regression",
    LinearRegression(),
    X_train, y_train, X_test, y_test
)
results.append(lr_result)

# 2. Decision Tree
dt_result = evaluate_model(
    "Decision Tree",
    DecisionTreeRegressor(max_depth=10, random_state=42),
    X_train, y_train, X_test, y_test
)
results.append(dt_result)

# 3. Random Forest (subset for speed on 1M rows)
print("\n  [Note: Using 100k sample for ensemble models — 1M row speed optimisation]")
idx = np.random.RandomState(42).choice(len(X_train), size=100_000, replace=False)
X_tr_sub = X_train[idx]
y_tr_sub = y_train[idx]

rf_result = evaluate_model(
    "Random Forest",
    RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42),
    X_tr_sub, y_tr_sub, X_test, y_test
)
results.append(rf_result)

# 4. Gradient Boosting
gb_result = evaluate_model(
    "Gradient Boosting",
    GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42),
    X_tr_sub, y_tr_sub, X_test, y_test
)
results.append(gb_result)

# ─────────────────────────────────────────────
# STEP 3: MODEL COMPARISON TABLE
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Model Comparison Table")
print("=" * 60)

comparison_df = pd.DataFrame([
    {k: v for k, v in r.items() if k not in ('y_pred', 'model_obj')}
    for r in results
])
print(comparison_df.to_string(index=False))

# ─────────────────────────────────────────────
# STEP 4: OVERFITTING / UNDERFITTING CHECK
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Overfitting & Underfitting Check")
print("=" * 60)

fig, ax = plt.subplots(figsize=(10, 5))
models_names = [r['Model'] for r in results]
train_r2s    = [r['Train R²'] for r in results]
test_r2s     = [r['Test R²'] for r in results]

x = np.arange(len(models_names))
width = 0.35
bars1 = ax.bar(x - width/2, train_r2s, width, label='Train R²', color='steelblue')
bars2 = ax.bar(x + width/2, test_r2s,  width, label='Test R²',  color='coral')

ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('R² Score', fontsize=12)
ax.set_title('Train vs Test R² — Overfitting Check', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models_names, rotation=15)
ax.legend()
ax.set_ylim(0, 1.05)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig("sprint2_overfitting_check.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: sprint2_overfitting_check.png")

# ─────────────────────────────────────────────
# STEP 5: METRIC BAR CHART
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Metrics Visualization")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Evaluation Metrics (Test Set)", fontsize=14, fontweight='bold')

metrics = ['Test R²', 'MAE', 'RMSE']
colors  = ['steelblue', 'coral', 'green']

for i, (metric, color) in enumerate(zip(metrics, colors)):
    values = comparison_df[metric].values
    axes[i].bar(comparison_df['Model'], values, color=color, edgecolor='white')
    axes[i].set_title(metric, fontsize=12)
    axes[i].set_ylabel(metric)
    axes[i].tick_params(axis='x', rotation=15)
    for j, v in enumerate(values):
        axes[i].text(j, v + max(values) * 0.01, f'{v:.3f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig("sprint2_metrics_comparison.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: sprint2_metrics_comparison.png")

# ─────────────────────────────────────────────
# STEP 6: ACTUAL vs PREDICTED (Best Model)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Actual vs Predicted – Best Model")
print("=" * 60)

best = max(results, key=lambda r: r['Test R²'])
print(f"   Best Model: {best['Model']} (Test R² = {best['Test R²']:.4f})")

sample_idx = np.random.choice(len(y_test), size=300, replace=False)
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(y_test[sample_idx], best['y_pred'][sample_idx], alpha=0.4, color='steelblue', s=20)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
        'r--', linewidth=2, label='Perfect Prediction')
ax.set_xlabel('Actual Mortality Rate (%)', fontsize=12)
ax.set_ylabel('Predicted Mortality Rate (%)', fontsize=12)
ax.set_title(f'Actual vs Predicted — {best["Model"]}', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig("sprint2_actual_vs_predicted.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: sprint2_actual_vs_predicted.png")

# ─────────────────────────────────────────────
# SAVE BEST BASELINE MODEL
# ─────────────────────────────────────────────
joblib.dump(best['model_obj'], "best_baseline_model.pkl")
joblib.dump(comparison_df, "sprint2_comparison_table.pkl")
print(f"\n✅ Saved: best_baseline_model.pkl ({best['Model']})")

# ─────────────────────────────────────────────
# SPRINT 2 DELIVERABLES SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("✅ SPRINT 2 COMPLETE – Deliverables Summary")
print("=" * 60)
print(comparison_df.to_string(index=False))
print(f"""
  ✔ 4 Models trained     : LR, DT, RF, GradBoost
  ✔ Metrics computed     : R², MAE, RMSE (test set)
  ✔ Overfitting checked  : Train vs Test R² comparison
  ✔ Best baseline model  : {best['Model']} (R² = {best['Test R²']:.4f})
  ✔ Saved                : best_baseline_model.pkl
  ✔ Plots saved          : 3 PNG files
""")
