"""
predict.py
==========
Loads the trained ANN and exposes:
  • evaluate_student()  – core prediction function (used by app.py too)
  • CLI mode           – run directly from terminal for quick checks
"""

import sys
import joblib
import numpy as np

# ── Load artefacts (shared by both CLI and Streamlit) ─────────────────────────
try:
    model  = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
except FileNotFoundError:
    print("[ERROR] model.joblib / scaler.joblib not found.")
    print("        Run  python train_ann.py  first.")
    sys.exit(1)


# ── Core Evaluation Function ───────────────────────────────────────────────────
def evaluate_student(
    attendance: float,
    assignment: float,
    quiz: float,
    mid: float,
    study_hours: float,
) -> dict:
    """
    Predict whether a student will Pass (1) or Fail (0).

    Parameters
    ----------
    attendance   : 0 – 100
    assignment   : 0 – 100
    quiz         : 0 – 100
    mid          : 0 – 100
    study_hours  : weekly study hours (0 – 20)

    Returns
    -------
    dict with keys:
        prediction   – 0 (Fail) or 1 (Pass)
        label        – "Pass" or "Fail"
        confidence   – probability of predicted class (0–1)
        pass_prob    – probability of Pass
        fail_prob    – probability of Fail
        performance  – "Low" / "Medium" / "High"
    """
    features = np.array([[attendance, assignment, quiz, mid, study_hours]])
    features_scaled = scaler.transform(features)

    prediction   = int(model.predict(features_scaled)[0])
    probabilities = model.predict_proba(features_scaled)[0]   # [P(Fail), P(Pass)]

    fail_prob = float(probabilities[0])
    pass_prob = float(probabilities[1])
    confidence = max(fail_prob, pass_prob)

    # Bonus: map to performance tier
    if pass_prob >= 0.80:
        performance = "High"
    elif pass_prob >= 0.50:
        performance = "Medium"
    else:
        performance = "Low"

    return {
        "prediction" : prediction,
        "label"      : "Pass" if prediction == 1 else "Fail",
        "confidence" : round(confidence * 100, 2),
        "pass_prob"  : round(pass_prob  * 100, 2),
        "fail_prob"  : round(fail_prob  * 100, 2),
        "performance": performance,
    }


# ── CLI Mode ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n── Student Performance Predictor (CLI) ──\n")

    def _get(prompt, lo=0, hi=100):
        while True:
            try:
                val = float(input(f"  {prompt}: "))
                if lo <= val <= hi:
                    return val
                print(f"  ⚠  Please enter a value between {lo} and {hi}.")
            except ValueError:
                print("  ⚠  Numbers only.")

    attendance  = _get("Attendance   (0–100)", 0, 100)
    assignment  = _get("Assignment   (0–100)", 0, 100)
    quiz        = _get("Quiz         (0–100)", 0, 100)
    mid         = _get("Mid Exam     (0–100)", 0, 100)
    study_hours = _get("Study Hours  (1–15) ", 0, 20)

    result = evaluate_student(attendance, assignment, quiz, mid, study_hours)

    print("\n" + "=" * 40)
    print(f"  Result      : {result['label']}")
    print(f"  Performance : {result['performance']}")
    print(f"  Pass Prob   : {result['pass_prob']}%")
    print(f"  Fail Prob   : {result['fail_prob']}%")
    print(f"  Confidence  : {result['confidence']}%")
    print("=" * 40 + "\n")
