# Week 4 : Logistic regression -- breast cancer classification
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, ConfusionMatrixDisplay)

# ---- Load: 30 features per tumour; 1 = malignant ----
data = load_breast_cancer(as_frame=True)
X = data.data
y = 1 - data.target                  # data set uses 0 = malignant
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---- Train and test ----
model = LogisticRegression(max_iter=10000)   # enough steps to converge
model.fit(X_train, y_train)
y_pred = model.predict(X_test)                    # class: 0 or 1
prob = model.predict_proba(X_test)[:, 1]          # P(malignant)
print("P(malignant), first 5:", prob[:5].round(3))
print("Predicted class      :", y_pred[:5])

# ---- Evaluate ----
print("\nAccuracy :", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred), 3))
print("Recall   :", round(recall_score(y_test, y_pred), 3))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["benign", "malignant"],
    cmap="Blues")
plt.show()
