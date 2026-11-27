# Week 8 : Naive Bayes classifier (Iris data set)
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

# ---- Load: 150 flowers, 4 measurements (cm), 3 species ----
data = load_iris(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---- Train: learn P(class) and the mean, variance of each feature ----
model = GaussianNB()
model.fit(X_train, y_train)
print("Prior P(class):", model.class_prior_.round(3))
print("\nMean of each feature in each class:")
names = ["sep_len", "sep_wid", "pet_len", "pet_wid"]   # short names
means = pd.DataFrame(model.theta_, columns=names)
means.index = data.target_names                       # species names
print(means.round(2))

# ---- Test ----
y_pred = model.predict(X_test)
prob = model.predict_proba(X_test)        # P(class | flower)
print("\nP(class | flower) for the first 3 test flowers:")
print(prob[:3].round(3))
print("Predicted:", y_pred[:3], "  Actual:", y_test.values[:3])
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=data.target_names, cmap="Blues")
plt.show()
