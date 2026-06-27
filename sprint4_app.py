# ============================================================
# SPRINT 4: DEPLOYMENT & MLOps
# File: app/app.py  — Streamlit Web Application
# Dataset: Global Health Statistics
# Model  : Predict Mortality Rate (%)
# Run    : streamlit run app.py
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import os
import logging
from datetime import datetime

# ─────────────────────────────────────────────
# LOGGING SETUP (MLOps)
# ─────────────────────────────────────────────
logging.basicConfig(
    filename="prediction_logs.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# LOAD ARTIFACTS
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model         = joblib.load("final_model.pkl")
    scaler        = joblib.load("scaler.pkl")
    feature_names = joblib.load("feature_names.pkl")
    final_feats   = joblib.load("final_features.pkl")
    return model, scaler, feature_names, final_feats

model, scaler, feature_names, final_feats = load_artifacts()

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🌍 Global Health — Mortality Predictor",
    page_icon="🏥",
    layout="wide"
)

# ─────────────────────────────────────────────
# SIDEBAR — Model Info
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/health-book.png", width=80)
    st.title("Model Info")
    st.markdown("""
    **Model:** Random Forest Regressor  
    **Target:** Mortality Rate (%)  
    **Dataset:** Global Health Statistics (1M rows)  
    **Sprint:** 4 / 4 — Deployment  
    """)
    st.divider()
    st.markdown("### 📊 Feature Count")
    st.metric("Selected Features", len(final_feats))
    st.metric("Original Features", len(feature_names))
    st.divider()
    st.markdown("### ⚙️ MLOps")
    log_exists = os.path.exists("prediction_logs.log")
    st.markdown(f"📁 Logging Active: {'✅' if log_exists else '❌'}")
    if os.path.exists("prediction_logs.log"):
        log_lines = open("prediction_logs.log").readlines()
        st.markdown(f"📝 Total Predictions Logged: **{len(log_lines)}**")

# ─────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────
st.title("🌍 Global Health — Mortality Rate Predictor")
st.markdown("""
> Predict the **Mortality Rate (%)** for a given disease and healthcare scenario using a 
> machine learning model trained on **1,000,000** global health records.
""")

tabs = st.tabs(["🔮 Predict", "📋 Batch Predict", "📈 Model Insights", "📝 Prediction Log"])

# ─────────────────────────────────────────────
# TAB 1: SINGLE PREDICTION
# ─────────────────────────────────────────────
with tabs[0]:
    st.header("🔮 Single Prediction")
    st.markdown("Fill in the health indicators below and click **Predict**.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📍 Disease Info")
        disease_category = st.selectbox(
            "Disease Category",
            ["Infectious", "Chronic", "Genetic", "Environmental", "Nutritional"]
        )
        age_group = st.selectbox(
            "Age Group",
            ["Children", "Adults", "Elderly", "Adolescents", "All Ages"]
        )
        gender = st.selectbox("Gender", ["Male", "Female", "Both"])
        treatment_type = st.selectbox(
            "Treatment Type",
            ["Medication", "Surgery", "Lifestyle Changes", "Vaccination", "Therapy"]
        )
        availability_vaccine = st.selectbox(
            "Vaccine/Treatment Available?",
            ["Yes", "No"]
        )

    with col2:
        st.subheader("🏥 Healthcare Access")
        prevalence_rate     = st.slider("Prevalence Rate (%)", 0.0, 100.0, 15.0, 0.1)
        incidence_rate      = st.slider("Incidence Rate (%)", 0.0, 50.0, 5.0, 0.1)
        healthcare_access   = st.slider("Healthcare Access (%)", 0.0, 100.0, 65.0, 0.5)
        doctors_per_1000    = st.slider("Doctors per 1000", 0.0, 10.0, 2.5, 0.1)
        hospital_beds       = st.slider("Hospital Beds per 1000", 0.0, 20.0, 4.0, 0.1)
        recovery_rate       = st.slider("Recovery Rate (%)", 0.0, 100.0, 70.0, 0.5)

    with col3:
        st.subheader("💰 Socioeconomic")
        avg_treatment_cost  = st.number_input("Avg Treatment Cost (USD)", 100, 100000, 5000, 100)
        dalys               = st.number_input("DALYs", 0, 100000, 5000, 100)
        improvement_5yr     = st.slider("Improvement in 5 Years (%)", -50.0, 100.0, 10.0, 0.5)
        per_capita_income   = st.number_input("Per Capita Income (USD)", 500, 100000, 15000, 500)
        education_index     = st.slider("Education Index", 0.0, 1.0, 0.6, 0.01)
        urbanization_rate   = st.slider("Urbanization Rate (%)", 0.0, 100.0, 55.0, 0.5)
        population_affected = st.number_input("Population Affected", 1000, 100000000, 500000, 1000)

    st.divider()

    if st.button("🔮 Predict Mortality Rate", type="primary", use_container_width=True):
        # --- Build base feature row (all original features, zeroed) ---
        row = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)

        # Fill numerical features
        num_map = {
            'year': 2023,
            'prevalence_rate_%': prevalence_rate,
            'incidence_rate_%': incidence_rate,
            'population_affected': population_affected,
            'healthcare_access_%': healthcare_access,
            'doctors_per_1000': doctors_per_1000,
            'hospital_beds_per_1000': hospital_beds,
            'average_treatment_cost_usd': avg_treatment_cost,
            'recovery_rate_%': recovery_rate,
            'dalys': dalys,
            'improvement_in_5_years_%': improvement_5yr,
            'per_capita_income_usd': per_capita_income,
            'education_index': education_index,
            'urbanization_rate_%': urbanization_rate,
            'gender': 1 if gender == "Male" else 0,
            'availability_of_vaccines_treatment': 1 if availability_vaccine == "Yes" else 0
        }
        for col, val in num_map.items():
            if col in row.columns:
                row[col] = val

        # One-hot encoded columns — set appropriate dummy
        ohe_map = {
            'disease_category': disease_category,
            'age_group': age_group,
            'treatment_type': treatment_type
        }
        for base, value in ohe_map.items():
            col_name = f"{base}_{value}"
            if col_name in row.columns:
                row[col_name] = 1

        # --- Feature Engineering (same as Sprint 3) ---
        if 'healthcare_access_%' in row.columns and 'doctors_per_1000' in row.columns:
            row['healthcare_x_doctors'] = row['healthcare_access_%'] * row['doctors_per_1000']
        if 'hospital_beds_per_1000' in row.columns and 'doctors_per_1000' in row.columns:
            row['beds_per_doctor'] = row['hospital_beds_per_1000'] / (row['doctors_per_1000'] + 1e-6)
        if 'per_capita_income_usd' in row.columns and 'education_index' in row.columns:
            row['socioeconomic_score'] = row['per_capita_income_usd'] * row['education_index']

        # --- Select & scale ---
        try:
            # Handle missing engineered features gracefully
            available_feats = [f for f in final_feats if f in row.columns]
            row_sel = row[available_feats].values

            prediction = model.predict(row_sel)[0]
            prediction = float(np.clip(prediction, 0, 100))

            # --- Display result ---
            col_r1, col_r2, col_r3 = st.columns(3)
            with col_r1:
                st.metric("Predicted Mortality Rate (%)", f"{prediction:.2f}%")
            with col_r2:
                risk = "🔴 High" if prediction > 15 else ("🟡 Moderate" if prediction > 5 else "🟢 Low")
                st.metric("Risk Level", risk)
            with col_r3:
                st.metric("Recovery Rate Input", f"{recovery_rate:.1f}%")

            # Progress bar visual
            st.markdown(f"#### Mortality Rate: `{prediction:.2f}%`")
            st.progress(min(prediction / 100, 1.0))

            # Log the prediction
            log_entry = {
                "timestamp"       : datetime.now().isoformat(),
                "prediction"      : round(prediction, 4),
                "disease_category": disease_category,
                "age_group"       : age_group,
                "gender"          : gender,
                "healthcare_access": healthcare_access,
                "doctors_per_1000": doctors_per_1000,
                "recovery_rate"   : recovery_rate,
                "per_capita_income": per_capita_income
            }
            logger.info(json.dumps(log_entry))

            # Save to CSV log
            log_df = pd.DataFrame([log_entry])
            log_path = "prediction_history.csv"
            if os.path.exists(log_path):
                log_df.to_csv(log_path, mode='a', header=False, index=False)
            else:
                log_df.to_csv(log_path, mode='w', header=True, index=False)

            st.success("✅ Prediction logged successfully.")

        except Exception as e:
            st.error(f"❌ Prediction failed: {e}")
            logger.error(f"Prediction error: {e}")

# ─────────────────────────────────────────────
# TAB 2: BATCH PREDICTION
# ─────────────────────────────────────────────
with tabs[1]:
    st.header("📋 Batch Prediction via CSV Upload")
    st.markdown("""
    Upload a CSV with the same columns as the original dataset.  
    The model will predict `mortality_rate_%` for each row.
    """)

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"✅ File uploaded: {batch_df.shape[0]} rows × {batch_df.shape[1]} columns")
            st.dataframe(batch_df.head(5))

            if st.button("Run Batch Prediction", type="primary"):
                # Build base rows
                batch_features = pd.DataFrame(np.zeros((len(batch_df), len(feature_names))),
                                              columns=feature_names)

                # Fill numerical columns where they exist
                for col in batch_df.columns:
                    clean_col = col.strip().lower().replace(' ', '_').replace('(','').replace(')','').replace('/','_')
                    if clean_col in batch_features.columns:
                        batch_features[clean_col] = batch_df[col].values

                # Feature engineering
                if 'healthcare_access_%' in batch_features.columns:
                    batch_features['healthcare_x_doctors'] = (
                        batch_features['healthcare_access_%'] * batch_features['doctors_per_1000']
                    )
                    batch_features['beds_per_doctor'] = (
                        batch_features['hospital_beds_per_1000'] / (batch_features['doctors_per_1000'] + 1e-6)
                    )
                    batch_features['socioeconomic_score'] = (
                        batch_features['per_capita_income_usd'] * batch_features['education_index']
                    )

                available_feats = [f for f in final_feats if f in batch_features.columns]
                batch_sel = batch_features[available_feats].values
                preds = model.predict(batch_sel)
                preds = np.clip(preds, 0, 100)

                batch_df['Predicted_Mortality_Rate (%)'] = preds.round(2)
                st.success(f"✅ Predictions complete for {len(batch_df)} rows!")
                st.dataframe(batch_df[['Predicted_Mortality_Rate (%)']].describe())

                csv_out = batch_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "⬇️ Download Predictions CSV",
                    data=csv_out,
                    file_name="batch_predictions.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"❌ Batch prediction error: {e}")

# ─────────────────────────────────────────────
# TAB 3: MODEL INSIGHTS
# ─────────────────────────────────────────────
with tabs[2]:
    st.header("📈 Model Insights")

    col_i1, col_i2 = st.columns(2)

    with col_i1:
        st.subheader("🏆 Selected Features")
        feats_df = pd.DataFrame({
            "Rank"   : range(1, len(final_feats) + 1),
            "Feature": final_feats,
            "Importance": model.feature_importances_
        })
        feats_df = feats_df.sort_values("Importance", ascending=False).reset_index(drop=True)
        st.dataframe(feats_df, use_container_width=True)

    with col_i2:
        st.subheader("📊 Feature Importance Chart")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, max(4, len(final_feats) * 0.35)))
        feats_df.set_index("Feature")["Importance"].sort_values().plot(
            kind='barh', ax=ax, color='steelblue'
        )
        ax.set_title("Feature Importances — Final Model")
        ax.set_xlabel("Importance Score")
        st.pyplot(fig)

    st.subheader("📦 Model Parameters")
    st.json(model.get_params())

# ─────────────────────────────────────────────
# TAB 4: PREDICTION LOG
# ─────────────────────────────────────────────
with tabs[3]:
    st.header("📝 Prediction Log")
    log_path = "prediction_history.csv"
    if os.path.exists(log_path):
        log_df = pd.read_csv(log_path, on_bad_lines='skip')
        st.metric("Total Predictions", len(log_df))

        col_l1, col_l2 = st.columns(2)
        with col_l1:
            avg_pred = log_df['prediction'].mean()
            st.metric("Average Predicted Mortality Rate", f"{avg_pred:.2f}%")
        with col_l2:
            st.metric("Last Prediction", f"{log_df['prediction'].iloc[-1]:.2f}%")

        st.dataframe(log_df.sort_values('timestamp', ascending=False), use_container_width=True)

        csv_log = log_df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Export Log CSV", csv_log, "prediction_log.csv", "text/csv")

        # Trend chart
        if len(log_df) >= 3:
            st.subheader("📉 Prediction Trend")
            st.line_chart(log_df['prediction'])
    else:
        st.info("No predictions made yet. Use the **Predict** tab to get started.")

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.divider()
st.markdown("""
<center>
🏥 <b>Global Health Mortality Predictor</b> | Built with Streamlit + Scikit-Learn<br>
Sprint 4 of 4 — Innomatics Research Labs ML Project Framework
</center>
""", unsafe_allow_html=True)