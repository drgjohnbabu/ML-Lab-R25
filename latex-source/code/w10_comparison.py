# Week 10 : Performance analysis of classification algorithms
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score)

# ---- Load and split: 1 = malignant (positive class) ----
data = load_breast_cancer(as_frame=True)
X, y = data.data, 1 - data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---- Scale the features (needed by KNN, SVM, logistic regression) ----
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---- The five classifiers ----
models = {"Logistic Regression": LogisticRegression(),
          "Decision Tree": DecisionTreeClassifier(random_state=42),
          "KNN": KNeighborsClassifier(),
          "SVM": SVC(),
          "Naive Bayes": GaussianNB()}

# ---- Train, test and measure each classifier ----
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results.append([name, accuracy_score(y_test, y_pred),
                    precision_score(y_test, y_pred),
                    recall_score(y_test, y_pred),
                    f1_score(y_test, y_pred)])

table = pd.DataFrame(results, columns=["Model", "Accuracy",
                                       "Precision", "Recall", "F1"])
print(table.round(3).to_string(index=False))

table.plot(x="Model", kind="bar", figsize=(9, 4), ylim=(0.8, 1.0))
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.show()
