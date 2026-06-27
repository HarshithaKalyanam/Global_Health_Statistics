# ============================================================
# SPRINT 3: OPTIMIZATION & FINAL MODEL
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

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.feature_selection import RFE
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression

# ─────────────────────────────────────────────
# LOAD DATA & ARTIFACTS FROM SPRINT 1 & 2
# ─────────────────────────────────────────────
print("=" * 60)
print("Loading Preprocessed Data & Sprint 2 Artifacts")
print("=" * 60)

X_train = np.load("X_train.npy")
X_test  = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test  = np.load("y_test.npy")
feature_names   = joblib.load("feature_names.pkl")
comparison_df   = joblib.load("sprint2_comparison_table.pkl")

print(f"✅ X_train: {X_train.shape} | X_test: {X_test.shape}")
print(f"✅ Features: {len(feature_names)}")

# ─────────────────────────────────────────────
# STEP 1: FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 1: Feature Engineering")
print("=" * 60)

# We work with arrays here; create a DataFrame for engineering
X_train_df = pd.DataFrame(X_train, columns=feature_names)
X_test_df  = pd.DataFrame(X_test,  columns=feature_names)

# Interaction: healthcare_access x doctors_per_1000
if 'healthcare_access_%' in X_train_df.columns and 'doctors_per_1000' in X_train_df.columns:
    X_train_df['healthcare_x_doctors']   = X_train_df['healthcare_access_%'] * X_train_df['doctors_per_1000']
    X_test_df['healthcare_x_doctors']    = X_test_df['healthcare_access_%']  * X_test_df['doctors_per_1000']
    print("   ✅ Created: healthcare_x_doctors (interaction term)")

# Ratio: hospital_beds per doctor
if 'hospital_beds_per_1000' in X_train_df.columns and 'doctors_per_1000' in X_train_df.columns:
    eps = 1e-6
    X_train_df['beds_per_doctor'] = X_train_df['hospital_beds_per_1000'] / (X_train_df['doctors_per_1000'] + eps)
    X_test_df['beds_per_doctor']  = X_test_df['hospital_beds_per_1000']  / (X_test_df['doctors_per_1000']  + eps)
    print("   ✅ Created: beds_per_doctor (ratio feature)")

# Socioeconomic score: per_capita x education_index
if 'per_capita_income_usd' in X_train_df.columns and 'education_index' in X_train_df.columns:
    X_train_df['socioeconomic_score'] = X_train_df['per_capita_income_usd'] * X_train_df['education_index']
    X_test_df['socioeconomic_score']  = X_test_df['per_capita_income_usd']  * X_test_df['education_index']
    print("   ✅ Created: socioeconomic_score (income × education)")

new_feature_names = list(X_train_df.columns)
X_train_eng = X_train_df.values
X_test_eng  = X_test_df.values
print(f"\n   Total features after engineering: {len(new_feature_names)}")

# ─────────────────────────────────────────────
# STEP 2: FEATURE SELECTION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Feature Selection")
print("=" * 60)

# Use a subset for faster RFE
idx = np.random.RandomState(42).choice(len(X_train_eng), size=50_000, replace=False)

# --- Method A: Feature Importance from RF ---
print("\n→ Method A: Random Forest Feature Importance")
rf_sel = RandomForestRegressor(n_estimators=50, max_depth=8, n_jobs=-1, random_state=42)
rf_sel.fit(X_train_eng[idx], y_train[idx])

importances = pd.Series(rf_sel.feature_importances_, index=new_feature_names)
importances_sorted = importances.sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(12, 6))
importances_sorted.head(20).plot(kind='bar', ax=ax, color='steelblue')
ax.set_title("Top 20 Feature Importances (Random Forest)", fontsize=13, fontweight='bold')
ax.set_ylabel("Importance Score")
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig("sprint3_feature_importances.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: sprint3_feature_importances.png")

# Select top-N features by importance
N = 20
top_features = importances_sorted.head(N).index.tolist()
print(f"\n   Top {N} features selected:\n   {top_features}")

feat_idx = [new_feature_names.index(f) for f in top_features]
X_train_sel = X_train_eng[:, feat_idx]
X_test_sel  = X_test_eng[:, feat_idx]
print(f"\n   ✅ X_train after selection: {X_train_sel.shape}")

# --- Method B: Correlation Filter (high correlation removal) ---
print("\n→ Method B: Remove Highly Correlated Features (>0.95)")
corr_matrix = pd.DataFrame(X_train_sel, columns=top_features).corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.95)]
if to_drop:
    print(f"   Dropping highly correlated: {to_drop}")
    keep_feats = [f for f in top_features if f not in to_drop]
    fidx2 = [top_features.index(f) for f in keep_feats]
    X_train_sel = X_train_sel[:, fidx2]
    X_test_sel  = X_test_sel[:, fidx2]
    top_features = keep_feats
else:
    print("   No highly correlated features found (threshold 0.95).")

print(f"\n✅ Final feature count after selection: {len(top_features)}")

# ─────────────────────────────────────────────
# STEP 3: HYPERPARAMETER TUNING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Hyperparameter Tuning (RandomizedSearchCV)")
print("=" * 60)

# Use sub-sample for tuning
idx2 = np.random.RandomState(0).choice(len(X_train_sel), size=30_000, replace=False)
X_tune = X_train_sel[idx2]
y_tune = y_train[idx2]

param_dist = {
    'n_estimators'   : [100, 200, 300],
    'max_depth'      : [8, 12, 16, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf' : [1, 2, 4],
    'max_features'   : ['sqrt', 'log2', 0.5]
}

rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)
random_search = RandomizedSearchCV(
    rf_base,
    param_distributions=param_dist,
    n_iter=15,
    cv=3,
    scoring='r2',
    verbose=1,
    random_state=42,
    n_jobs=-1
)
random_search.fit(X_tune, y_tune)

best_params = random_search.best_params_
print(f"\n✅ Best Hyperparameters found:\n   {best_params}")
print(f"   Best CV R²: {random_search.best_score_:.4f}")

# ─────────────────────────────────────────────
# STEP 4: BUILD FINAL MODEL
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Train Final Optimized Model")
print("=" * 60)

final_model = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
final_model.fit(X_train_sel, y_train)
print("✅ Final model trained on full training set with selected features.")

# ─────────────────────────────────────────────
# STEP 5: FINAL EVALUATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Final Evaluation on Unseen Test Data")
print("=" * 60)

y_pred_final = final_model.predict(X_test_sel)

final_r2   = r2_score(y_test, y_pred_final)
final_mae  = mean_absolute_error(y_test, y_pred_final)
final_rmse = np.sqrt(mean_squared_error(y_test, y_pred_final))

print(f"\n  ┌─────────────────────────────────────┐")
print(f"  │     FINAL MODEL — TEST PERFORMANCE  │")
print(f"  ├─────────────────────────────────────┤")
print(f"  │  R²   Score : {final_r2:.4f}               │")
print(f"  │  MAE        : {final_mae:.4f}               │")
print(f"  │  RMSE       : {final_rmse:.4f}               │")
print(f"  └─────────────────────────────────────┘")

# Compare with Sprint 2 baseline
baseline_r2 = comparison_df['Test R²'].max()
improvement = ((final_r2 - baseline_r2) / abs(baseline_r2)) * 100
print(f"\n  Baseline Best R² (Sprint 2) : {baseline_r2:.4f}")
print(f"  Final Model R²              : {final_r2:.4f}")
print(f"  Improvement                 : {improvement:+.2f}%")

# Residual plot
residuals = y_test - y_pred_final
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Final Model — Residual Analysis", fontsize=14, fontweight='bold')

axes[0].scatter(y_pred_final[:2000], residuals[:2000], alpha=0.3, color='steelblue', s=15)
axes[0].axhline(0, color='red', linestyle='--')
axes[0].set_xlabel("Predicted Values")
axes[0].set_ylabel("Residuals")
axes[0].set_title("Residuals vs Predicted")

axes[1].hist(residuals, bins=60, color='coral', edgecolor='white')
axes[1].set_xlabel("Residual Value")
axes[1].set_ylabel("Frequency")
axes[1].set_title("Residual Distribution")

plt.tight_layout()
plt.savefig("sprint3_residuals.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: sprint3_residuals.png")

# Actual vs Predicted (Final)
sample_idx = np.random.choice(len(y_test), 500, replace=False)
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(y_test[sample_idx], y_pred_final[sample_idx], alpha=0.4, color='steelblue', s=20)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_xlabel("Actual Mortality Rate (%)")
ax.set_ylabel("Predicted Mortality Rate (%)")
ax.set_title("Final Model: Actual vs Predicted", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("sprint3_actual_vs_predicted.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: sprint3_actual_vs_predicted.png")

# ─────────────────────────────────────────────
# STEP 6: MODEL SERIALIZATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Model Serialization")
print("=" * 60)

joblib.dump(final_model,  "final_model.pkl")
joblib.dump(top_features, "final_features.pkl")

print("✅ Saved: final_model.pkl")
print("✅ Saved: final_features.pkl")

# ─────────────────────────────────────────────
# INTERPRETATION: Feature Importances (Final)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("Model Interpretation: Top Feature Importances")
print("=" * 60)

final_importances = pd.Series(final_model.feature_importances_, index=top_features).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 6))
final_importances.plot(kind='barh', ax=ax, color='steelblue')
ax.set_title("Final Model — Feature Importances", fontsize=13, fontweight='bold')
ax.set_xlabel("Importance Score")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("sprint3_final_feature_importances.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: sprint3_final_feature_importances.png")

for feat, score in final_importances.items():
    print(f"   {feat:<40} : {score:.4f}")

# ─────────────────────────────────────────────
# SPRINT 3 DELIVERABLES SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("✅ SPRINT 3 COMPLETE – Deliverables Summary")
print("=" * 60)
print(f"""
  ✔ Feature Engineering  : 3 new features created (interaction, ratio, socioeconomic)
  ✔ Feature Selection    : RF Importance + Correlation filter → {len(top_features)} features
  ✔ Hyperparameter Tuning: RandomizedSearchCV (15 iterations, 3-fold CV)
  ✔ Best Params          : {best_params}
  ✔ Final Model          : RandomForestRegressor (optimized)
  ✔ Test R²              : {final_r2:.4f}
  ✔ Test MAE             : {final_mae:.4f}
  ✔ Test RMSE            : {final_rmse:.4f}
  ✔ Improvement vs Sprint 2 baseline: {improvement:+.2f}%
  ✔ Saved                : final_model.pkl, final_features.pkl
  ✔ Plots saved          : 4 PNG files
""")
