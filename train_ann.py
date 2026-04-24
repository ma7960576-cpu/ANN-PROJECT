"""
train_ann.py
============
Trains an ANN (MLPClassifier) on the student performance dataset,
evaluates it, and saves the model + scaler to disk.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

# ── 1. Load Dataset ────────────────────────────────────────────────────────────
print("=" * 60)
print("  STUDENT PERFORMANCE – ANN TRAINER")
print("=" * 60)

df = pd.read_excel("dataset.xlsx")
print(f"\n[DATA] Shape: {df.shape}")
print(df.head())

# ── 2. Feature / Target Split ──────────────────────────────────────────────────
FEATURES = ["attendance", "assignment", "quiz", "mid", "study_hours"]
TARGET   = "result"

X = df[FEATURES].values
y = df[TARGET].values

print(f"\n[INFO] Features : {FEATURES}")
print(f"[INFO] Target   : {TARGET}  |  Classes: {np.unique(y)}")
print(f"[INFO] Class distribution → Pass(1): {(y==1).sum()} | Fail(0): {(y==0).sum()}")

# ── 3. Train / Test Split ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n[SPLIT] Train: {len(X_train)} | Test: {len(X_test)}")

# ── 4. Scaling ─────────────────────────────────────────────────────────────────
# ANN uses gradient descent; features on different scales cause slow / poor convergence.
# StandardScaler centres each feature to mean=0, std=1.
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)   # fit ONLY on training data
X_test_sc  = scaler.transform(X_test)        # reuse same scale for test data

# ── 5. Build & Train ANN ───────────────────────────────────────────────────────
# Architecture: 5 inputs → hidden(64, 32) → 1 output (binary)
model = MLPClassifier(
    hidden_layer_sizes=(64, 32),   # two hidden layers
    activation="relu",             # ReLU: fast, avoids vanishing gradient
    solver="adam",                 # adaptive lr optimizer
    max_iter=1000,
    random_state=42,
    verbose=True,
)

print("\n[TRAINING] Starting …\n")
model.fit(X_train_sc, y_train)

print(f"\n[TRAINING] Converged: {model.n_iter_} iterations")

# ── 6. Evaluate ────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_sc)
acc    = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print(f"  ACCURACY : {acc * 100:.2f}%")
print("=" * 60)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

# ── 7. Confusion Matrix Plot ───────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fail", "Pass"])
fig, ax = plt.subplots(figsize=(5, 4))
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix – Test Set", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("[PLOT] confusion_matrix.png saved")

# ── 8. Loss Curve ──────────────────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(7, 4))
ax2.plot(model.loss_curve_, color="#4C72B0", linewidth=2)
ax2.set_title("Training Loss Curve", fontsize=13, fontweight="bold")
ax2.set_xlabel("Iterations")
ax2.set_ylabel("Loss")
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=150)
print("[PLOT] loss_curve.png saved")

# ── 9. Save Model & Scaler ─────────────────────────────────────────────────────
joblib.dump(model,  "model.joblib")
joblib.dump(scaler, "scaler.joblib")
print("\n[SAVED] model.joblib  ✓")
print("[SAVED] scaler.joblib ✓")
print("\n[DONE] Training complete.\n")
