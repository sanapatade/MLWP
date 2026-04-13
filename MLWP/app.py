import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap

# Set page configuration
st.set_page_config(page_title="Student Performance Predictor XAI", layout="wide", page_icon="🎓")

# Custom CSS for UI Enhancement
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
    .stButton>button {
        background-color: #2980b9;
        color: white;
        font-size: 18px;
        border-radius: 8px;
        width: 100%;
        padding: 10px;
        margin-top: 20px;
    }
    .stButton>button:hover {
        background-color: #3498db;
        color: white;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# App Title and Description
st.title("🎓 Student Performance Predictor (XAI)")
st.markdown("""
This system predicts whether a student will **Pass** or **Fail** the math exam and utilizes **Explainable AI (XAI)** to tell you exactly *why* it made that decision based on their profile.
""")
st.write("---")

# Load saved models and preprocessors safely
@st.cache_resource
def load_assets():
    try:
        model = joblib.load("best_model.pkl")
        scaler = joblib.load("scaler.pkl")
        encoders = joblib.load("label_encoders.pkl")
        averages = joblib.load("averages.pkl")
        return model, scaler, encoders, averages
    except FileNotFoundError:
        st.error("Error: Model files not found. Please run 'train_model.py' firsthand.")
        st.stop()

model, scaler, encoders, dataset_averages = load_assets()

st.subheader("📝 Enter Student Details:")

# Creating two columns for better layout
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["female", "male"])
    parent_education = st.selectbox("Parental Level of Education", 
                                  ["some high school", "high school", "some college", 
                                   "associate's degree", "bachelor's degree", "master's degree"])

with col2:
    test_prep = st.selectbox("Test Preparation Course", ["none", "completed"])
    
    # Numeric Inputs
    class_attendance = st.number_input("Class Attendance Percentage (0-100)", min_value=0, max_value=100, value=80)
    pervious_exam_marks = st.number_input("Pervious Exam Marks Percentage (0-100)", min_value=0, max_value=100, value=70)
    previous_result = st.number_input("Previous Year Result (Percentage) (0-100)", min_value=0, max_value=100, value=70)

st.write("---")

# Predict Button
if st.button("🔍 Predict Result & Generate Report"):
    
    # 1. Create a dictionary from user input
    input_data = {
        'gender': gender,
        'class attendance percentage': class_attendance,
        'parental level of education': parent_education,
        'test preparation course': test_prep,
        'pervious exam marks percentage': pervious_exam_marks,
        'previous year result (percentage)': previous_result
    }
    
    # 2. Convert to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Preserve raw input for comparison later
    raw_input_df = input_df.copy()
    
    # 3. Apply Label Encoding to categorical features
    categorical_cols = ['gender', 'parental level of education', 'test preparation course']
    for col in categorical_cols:
        input_df[col] = encoders[col].transform(input_df[col])
        
    # 4. Apply StandardScaler to numeric features
    numeric_cols = ['class attendance percentage', 'pervious exam marks percentage', 'previous year result (percentage)']
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])
    
    # 5. Make Prediction
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    pass_prob = probabilities[1] * 100
    fail_prob = probabilities[0] * 100
    
    # 6. SHAP Explainability computation
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)
    
    # Random Forest shap_values returns a list for binary classification [Fail array, Pass array]
    # We focus on the Pass array to see what increases/decreases passing chances
    shap_pass = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0,:,1] if len(shap_values.shape) > 2 else shap_values[0]
    
    # Organize SHAP data
    feature_names = input_df.columns
    contributions = pd.DataFrame({'Feature': feature_names, 'SHAP Value': shap_pass})
    
    # For UI presentation, calculate percentages
    total_impact = contributions['SHAP Value'].abs().sum()
    if total_impact > 0:
        contributions['Impact (%)'] = (contributions['SHAP Value'].abs() / total_impact) * 100
    else:
        contributions['Impact (%)'] = 0.0
        
    contributions = contributions.sort_values(by='Impact (%)', ascending=False)
    
    positive_factors = contributions[contributions['SHAP Value'] > 0]
    negative_factors = contributions[contributions['SHAP Value'] < 0]
    
    # ==========================
    # DISPLAY: EXPLAINABLE AI REPORT
    # ==========================
    st.markdown("---")
    st.header("🧠 Explainable AI Report")
    
    # A) Prediction Result
    st.subheader("1. Prediction Result")
    r_col1, r_col2 = st.columns([1, 1])
    with r_col1:
        if prediction == 1:
            st.success("### ✔️ Predicted: PASS\nThe system predicts this student will pass the math exam.")
        else:
            st.error("### ✖️ Predicted: FAIL\nThe system predicts this student will fail the math exam.")
    with r_col2:
        st.info(f"### Target Confidence\nPass: **{pass_prob:.1f}%** | Fail: **{fail_prob:.1f}%**")
        
    # B) Final Explanation Summary
    st.subheader("2. Final Explanation Summary")
    
    # Dynamic text generation based on SHAP
    top_pos = positive_factors.iloc[0]['Feature'] if not positive_factors.empty else "None"
    top_neg = negative_factors.iloc[0]['Feature'] if not negative_factors.empty else "None"
    
    if prediction == 1:
        st.markdown(f"> **Why are they passing?** The model predicts a pass primarily because of their **{top_pos}**, which had the strongest positive influence on this outcome. The student is achieving strong results despite any minor drawbacks, such as their **{top_neg}**.")
    else:
        st.markdown(f"> **Why are they failing?** The model predicts a fail largely due to their **{top_neg}**, which heavily dragged their score down. While indicators like their **{top_pos}** provided some positive momentum, it wasn't enough to secure a passing grade.")

    # C) Feature Contribution & Risk Factors
    st.write("---")
    c_col1, c_col2 = st.columns(2)
    
    with c_col1:
        st.subheader("3. Key Factors (+) ")
        st.markdown("*Features pushing the student towards a PASS result.*")
        for _, row in positive_factors.iterrows():
            st.markdown(f"🟢 **{row['Feature'].title()}:** {row['Impact (%)']:.1f}% impact")

    with c_col2:
        st.subheader("4. Risk Factors (-) ")
        st.markdown("*Features pulling the student towards a FAIL result.*")
        for _, row in negative_factors.iterrows():
            st.markdown(f"🔴 **{row['Feature'].title()}:** {row['Impact (%)']:.1f}% impact")
            
    # D) Comparison with Average Student
    st.write("---")
    st.subheader("5. Comparison with Average Student")
    st.markdown("Compare the inputted stats against the average student records in the dataset.")
    
    cols = st.columns(len(feature_names))
    for i, feature in enumerate(feature_names):
        val = raw_input_df.iloc[0][feature]
        avg_val = dataset_averages[feature]
        
        with cols[i]:
            if isinstance(val, (int, float)):
                # Calculate delta for numerics
                delta = float(val - avg_val)
                st.metric(label=feature.title(), value=f"{val}", delta=f"{delta:.1f}")
            else:
                # Text comparison for categoricals
                match_status = "Same" if val == avg_val else "Diff"
                st.metric(label=feature.title(), value=str(val).title(), delta=f"Avg: {str(avg_val).title()}", delta_color="off")
                
    st.write("---")
    st.caption("🔍 Interpretability powered by SHAP (SHapley Additive exPlanations) & Streamlit.")
