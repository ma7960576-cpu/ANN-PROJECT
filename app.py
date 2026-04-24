"""
app.py
======
Streamlit UI for the Student Performance Evaluator.

Run:
    streamlit run app.py
"""

import streamlit as st
import joblib
import numpy as np
import os

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Evaluator",
    page_icon="🎓",
    layout="centered",
)

# ── Load Model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

try:
    model, scaler = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


# ── Evaluation Function (mirrors predict.py) ───────────────────────────────────
def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    features = np.array([[attendance, assignment, quiz, mid, study_hours]])
    features_scaled = scaler.transform(features)

    prediction    = int(model.predict(features_scaled)[0])
    probabilities = model.predict_proba(features_scaled)[0]

    fail_prob = float(probabilities[0])
    pass_prob = float(probabilities[1])
    confidence = max(fail_prob, pass_prob)

    if pass_prob >= 0.80:
        performance = "High 🏆"
    elif pass_prob >= 0.50:
        performance = "Medium 📈"
    else:
        performance = "Low ⚠️"

    return {
        "prediction" : prediction,
        "label"      : "✅ Pass" if prediction == 1 else "❌ Fail",
        "confidence" : round(confidence * 100, 2),
        "pass_prob"  : round(pass_prob  * 100, 2),
        "fail_prob"  : round(fail_prob  * 100, 2),
        "performance": performance,
    }


# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🎓 Student Performance Evaluator")
st.caption("Powered by an Artificial Neural Network (ANN) — MLPClassifier")
st.markdown("---")

if not model_loaded:
    st.error(
        "⚠️ Model not found! Run `python train_ann.py` first to train and save the model."
    )
    st.stop()

st.subheader("📋 Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    attendance  = st.slider("🏫 Attendance (%)",   min_value=0,  max_value=100, value=75, step=1)
    assignment  = st.slider("📝 Assignment Score",  min_value=0,  max_value=100, value=70, step=1)
    quiz        = st.slider("❓ Quiz Score",        min_value=0,  max_value=100, value=60, step=1)

with col2:
    mid         = st.slider("📖 Mid Exam Score",   min_value=0,  max_value=100, value=55, step=1)
    study_hours = st.slider("⏰ Weekly Study Hours", min_value=1, max_value=15,  value=8,  step=1)

st.markdown("---")

if st.button("🔍 Evaluate Student", use_container_width=True, type="primary"):
    result = evaluate_student(attendance, assignment, quiz, mid, study_hours)

    st.markdown("## 📊 Prediction Result")

    res_col1, res_col2, res_col3 = st.columns(3)
    with res_col1:
        st.metric("Result",       result["label"])
    with res_col2:
        st.metric("Performance",  result["performance"])
    with res_col3:
        st.metric("Confidence",   f"{result['confidence']}%")

    st.markdown("### Probability Breakdown")
    prob_col1, prob_col2 = st.columns(2)
    with prob_col1:
        st.progress(result["pass_prob"] / 100)
        st.caption(f"Pass Probability: **{result['pass_prob']}%**")
    with prob_col2:
        st.progress(result["fail_prob"] / 100)
        st.caption(f"Fail Probability: **{result['fail_prob']}%**")

    st.markdown("---")

    # Personalised advice
    st.markdown("### 💡 Feedback")
    if result["prediction"] == 1:
        st.success(
            f"Great! This student is predicted to **Pass** with {result['pass_prob']}% confidence. "
            "Keep up the consistent effort in attendance, assignments, and study hours."
        )
    else:
        tips = []
        if attendance < 60:
            tips.append("📌 Improve attendance (currently below 60%)")
        if study_hours < 6:
            tips.append("📌 Increase weekly study hours (aim for 6+)")
        if quiz < 50:
            tips.append("📌 Focus on quiz preparation")
        if mid < 40:
            tips.append("📌 Revise mid-exam topics more thoroughly")

        tip_text = "\n".join(tips) if tips else "📌 Consistent improvement across all areas is recommended."
        st.warning(
            f"⚠️ This student is at risk of **Failing**. Suggested improvements:\n\n{tip_text}"
        )

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "📌 Model: MLPClassifier (64 → 32 neurons, ReLU, Adam optimizer) | "
    "Dataset: 600 synthetic student records"
)

# Optional: show confusion matrix if it exists
if os.path.exists("confusion_matrix.png"):
    with st.expander("📉 View Model Evaluation Charts"):
        st.image("confusion_matrix.png", caption="Confusion Matrix", width=400)
        if os.path.exists("loss_curve.png"):
            st.image("loss_curve.png", caption="Training Loss Curve", width=500)
