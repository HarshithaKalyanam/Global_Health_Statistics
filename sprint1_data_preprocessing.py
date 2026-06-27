# ============================================================
# SPRINT 1: DATA UNDERSTANDING & PREPROCESSING
# Dataset: Global Health Statistics (1,000,000 rows x 22 cols)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# STEP 1: DATA COLLECTION & LOADING
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Loading Dataset")
print("=" * 60)

df = pd.read_csv("Global_Health_Statistics.csv")

print(f"✅ Dataset Loaded Successfully!")
print(f"   Rows    : {df.shape[0]:,}")
print(f"   Columns : {df.shape[1]}")
print(f"\nColumn Names:\n{df.columns.tolist()}")

# ─────────────────────────────────────────────
# STEP 2: INITIAL DATA INSPECTION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Initial Data Inspection")
print("=" * 60)

print("\n--- HEAD (first 5 rows) ---")
print(df.head())

print("\n--- TAIL (last 5 rows) ---")
print(df.tail())

print("\n--- INFO ---")
df.info()

print("\n--- DESCRIBE (numerical) ---")
print(df.describe())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print(f"Total duplicates: {df.duplicated().sum()}")

print("\n--- UNIQUE VALUE COUNTS (categorical) ---")
cat_cols = ['Country', 'Disease Name', 'Disease Category', 'Age Group',
            'Gender', 'Treatment Type', 'Availability of Vaccines/Treatment']
for col in cat_cols:
    print(f"  {col}: {df[col].nunique()} unique values → {df[col].unique()[:5]}")

# ─────────────────────────────────────────────
# STEP 3: DATA CLEANING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Data Cleaning")
print("=" * 60)

# Remove duplicates (if any)
before = len(df)
df.drop_duplicates(inplace=True)
after = len(df)
print(f"✅ Duplicates removed: {before - after}")

# Standardize column names (strip spaces, lowercase)
df.columns = df.columns.str.strip().str.replace(' ', '_').str.replace('(', '').str.replace(')', '').str.replace('/', '_').str.lower()
print(f"\n✅ Cleaned Column Names:\n{df.columns.tolist()}")

# Handle missing values (none here, but shown for completeness)
num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
cat_cols_clean = df.select_dtypes(include='object').columns.tolist()

for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)
        print(f"   Imputed {col} with median")

for col in cat_cols_clean:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)
        print(f"   Imputed {col} with mode")

print(f"\n✅ Missing values after cleaning: {df.isnull().sum().sum()}")

# ─────────────────────────────────────────────
# STEP 4: EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Exploratory Data Analysis (EDA)")
print("=" * 60)

# Use a sample for faster plotting on 1M rows
df_sample = df.sample(n=10000, random_state=42)

# --- Univariate Analysis ---
print("\n→ Univariate Analysis: Distribution plots")

fig, axes = plt.subplots(3, 3, figsize=(18, 14))
fig.suptitle("Univariate: Numerical Feature Distributions", fontsize=16, fontweight='bold')

uni_cols = ['prevalence_rate_%', 'mortality_rate_%', 'recovery_rate_%',
            'healthcare_access_%', 'doctors_per_1000', 'hospital_beds_per_1000',
            'average_treatment_cost_usd', 'dalys', 'improvement_in_5_years_%']

for i, col in enumerate(uni_cols):
    ax = axes[i // 3][i % 3]
    df_sample[col].hist(bins=40, ax=ax, color='steelblue', edgecolor='white')
    ax.set_title(col.replace('_', ' ').title(), fontsize=10)
    ax.set_xlabel('')
    ax.set_ylabel('Frequency')

plt.tight_layout()
plt.savefig("eda_univariate_distributions.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_univariate_distributions.png")

# --- Categorical counts ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Categorical Feature Counts", fontsize=14, fontweight='bold')

df_sample['disease_category'].value_counts().plot(kind='bar', ax=axes[0], color='coral')
axes[0].set_title("Disease Category")
axes[0].tick_params(axis='x', rotation=45)

df_sample['gender'].value_counts().plot(kind='bar', ax=axes[1], color='teal')
axes[1].set_title("Gender")

df_sample['age_group'].value_counts().plot(kind='bar', ax=axes[2], color='purple')
axes[2].set_title("Age Group")
axes[2].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig("eda_categorical_counts.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_categorical_counts.png")

# --- Bivariate Analysis ---
print("\n→ Bivariate Analysis: Feature vs Target (mortality_rate_%)")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Bivariate: Features vs Mortality Rate (%)", fontsize=14, fontweight='bold')

df_sample.plot.scatter(x='healthcare_access_%', y='mortality_rate_%', ax=axes[0], alpha=0.3, color='steelblue')
axes[0].set_title("Healthcare Access vs Mortality Rate")

df_sample.plot.scatter(x='doctors_per_1000', y='mortality_rate_%', ax=axes[1], alpha=0.3, color='coral')
axes[1].set_title("Doctors per 1000 vs Mortality Rate")

df_sample.plot.scatter(x='recovery_rate_%', y='mortality_rate_%', ax=axes[2], alpha=0.3, color='green')
axes[2].set_title("Recovery Rate vs Mortality Rate")

plt.tight_layout()
plt.savefig("eda_bivariate.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_bivariate.png")

# --- Multivariate: Correlation Heatmap ---
print("\n→ Multivariate Analysis: Correlation Heatmap")

corr_cols = ['prevalence_rate_%', 'incidence_rate_%', 'mortality_rate_%',
             'healthcare_access_%', 'doctors_per_1000', 'hospital_beds_per_1000',
             'recovery_rate_%', 'dalys', 'improvement_in_5_years_%',
             'per_capita_income_usd', 'education_index', 'urbanization_rate_%']

fig, ax = plt.subplots(figsize=(14, 10))
corr = df_sample[corr_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax,
            linewidths=0.5, square=True, cbar_kws={"shrink": 0.8})
ax.set_title("Correlation Heatmap – Global Health Statistics", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("eda_correlation_heatmap.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_correlation_heatmap.png")

# ─────────────────────────────────────────────
# STEP 5: OUTLIER DETECTION & TREATMENT
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Outlier Detection & Treatment")
print("=" * 60)

outlier_cols = ['mortality_rate_%', 'doctors_per_1000', 'average_treatment_cost_usd',
                'dalys', 'per_capita_income_usd']

fig, axes = plt.subplots(1, len(outlier_cols), figsize=(20, 5))
fig.suptitle("Boxplots for Outlier Detection", fontsize=14, fontweight='bold')

for i, col in enumerate(outlier_cols):
    df_sample[col].plot(kind='box', ax=axes[i], color='steelblue')
    axes[i].set_title(col.replace('_', ' ').title(), fontsize=9)

plt.tight_layout()
plt.savefig("eda_outlier_boxplots.png", dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_outlier_boxplots.png")

# Cap outliers using IQR method
def cap_outliers_iqr(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before = ((df[col] < lower) | (df[col] > upper)).sum()
    df[col] = df[col].clip(lower, upper)
    print(f"   {col}: {before:,} outliers capped → [{lower:.2f}, {upper:.2f}]")
    return df

for col in outlier_cols:
    df = cap_outliers_iqr(df, col)

print(f"\n✅ Outlier treatment complete.")

# ─────────────────────────────────────────────
# STEP 6: FEATURE ENCODING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Feature Encoding")
print("=" * 60)

# Binary columns → Label Encoding
le = LabelEncoder()
binary_cols = ['gender', 'availability_of_vaccines_treatment']
for col in binary_cols:
    df[col] = le.fit_transform(df[col])
    print(f"   Label Encoded: {col}")

# Multi-class categorical → One-Hot Encoding
ohe_cols = ['disease_category', 'age_group', 'treatment_type']
df = pd.get_dummies(df, columns=ohe_cols, drop_first=True)
print(f"\n   One-Hot Encoded: {ohe_cols}")

# Drop high-cardinality text columns not useful as features
drop_cols = ['country', 'disease_name']
df.drop(columns=drop_cols, inplace=True)
print(f"\n   Dropped high-cardinality columns: {drop_cols}")

print(f"\n✅ Dataset shape after encoding: {df.shape}")

# ─────────────────────────────────────────────
# STEP 7: FEATURE SCALING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: Feature Scaling")
print("=" * 60)

TARGET = 'mortality_rate_%'
FEATURES = [col for col in df.columns if col != TARGET]

X = df[FEATURES]
y = df[TARGET]

# Train-Test Split first, then scale
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape[0]:,} | Test size: {X_test.shape[0]:,}")

# Scale — fit ONLY on training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✅ StandardScaler applied (fit on train only)")

# ─────────────────────────────────────────────
# STEP 8: SAVE CLEAN DATASET
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8: Save Preprocessed Data")
print("=" * 60)

import joblib
import numpy as np

# Save split arrays
np.save("X_train.npy", X_train_scaled)
np.save("X_test.npy", X_test_scaled)
np.save("y_train.npy", y_train.values)
np.save("y_test.npy", y_test.values)
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "feature_names.pkl")

print("✅ Saved: X_train.npy, X_test.npy, y_train.npy, y_test.npy")
print("✅ Saved: scaler.pkl, feature_names.pkl")

# ─────────────────────────────────────────────
# SPRINT 1 DELIVERABLES SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("✅ SPRINT 1 COMPLETE – Deliverables Summary")
print("=" * 60)
print(f"""
  ✔ Dataset loaded       : {df.shape[0]:,} rows × {df.shape[1]} columns
  ✔ Missing values       : 0 (clean dataset)
  ✔ Duplicates removed   : checked & handled
  ✔ Outliers treated     : IQR capping on 5 columns
  ✔ Encoding applied     : LabelEncoder + OneHotEncoder
  ✔ Target variable      : mortality_rate_%  (Regression)
  ✔ Train/Test split     : 80% / 20%
  ✔ Feature scaling      : StandardScaler (fit on train only)
  ✔ EDA plots saved      : 5 PNG files
  ✔ Preprocessed arrays  : saved as .npy + .pkl files
""")
