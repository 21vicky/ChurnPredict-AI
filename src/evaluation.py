
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

# =====================================
# 1. LOAD DATA AND MODEL
# =====================================

df = pd.read_csv("data/cleaned_churn.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = joblib.load("models/best_model.joblib")

os.makedirs("outputs", exist_ok=True)

# =====================================
# 2. PREDICTIONS
# =====================================

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("\n========== FINAL MODEL EVALUATION ==========")

print(classification_report(
    y_test,
    predictions,
    target_names=["No Churn", "Churn"]
))

# =====================================
# 3. CONFUSION MATRIX
# =====================================

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["No Churn", "Churn"],
    cmap="Blues",
    ax=ax
)

ax.set_title("Customer Churn - Confusion Matrix")

plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=300)
plt.close()

# =====================================
# 4. ROC CURVE
# =====================================

fpr, tpr, thresholds = roc_curve(
    y_test,
    probabilities
)

roc_auc = roc_auc_score(y_test, probabilities)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC={roc_auc:.3f})"
)

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/roc_curve.png", dpi=300)
plt.close()

# =====================================
# 5. PRECISION RECALL CURVE
# =====================================

precision, recall, thresholds = precision_recall_curve(
    y_test,
    probabilities
)

pr_auc = average_precision_score(
    y_test,
    probabilities
)

plt.figure(figsize=(7, 5))

plt.plot(
    recall,
    precision,
    label=f"PR-AUC={pr_auc:.3f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/precision_recall_curve.png", dpi=300)
plt.close()

# =====================================
# 6. FEATURE IMPORTANCE
# =====================================

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()

coefficients = classifier.coef_[0]

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients,
    "Importance": abs(coefficients)
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 15 CHURN FEATURES ==========")
print(importance_df.head(15).to_string(index=False))

importance_df.to_csv(
    "outputs/feature_importance.csv",
    index=False
)

# Plot top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Absolute Coefficient")
plt.title("Top 15 Customer Churn Features")

plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=300)
plt.close()

print("\n========== EVALUATION COMPLETED ==========")
print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))
print("All evaluation files saved successfully!")
