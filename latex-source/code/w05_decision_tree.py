# Week 5 : Decision tree and parameter tuning
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree

# ---- Load: breast cancer data set (0 = malignant, 1 = benign) ----
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---- Default tree: grows until every leaf is pure ----
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
print("Default tree -> depth:", tree.get_depth(),
      " train acc:", round(tree.score(X_train, y_train), 3),
      " test acc:", round(tree.score(X_test, y_test), 3))

# ---- Parameter tuning: try every combination with 5-fold CV ----
params = {"criterion": ["gini", "entropy"],
          "max_depth": [2, 3, 4, 5, None],
          "min_samples_split": [2, 10, 20]}
model = DecisionTreeClassifier(random_state=42)
grid = GridSearchCV(model, params, cv=5)
grid.fit(X_train, y_train)
best = grid.best_estimator_
print("\nBest parameters:")
print(grid.best_params_)
print("Tuned tree   -> depth:", best.get_depth(),
      " train acc:", round(best.score(X_train, y_train), 3),
      " test acc:", round(best.score(X_test, y_test), 3))

# ---- Draw the top levels of the tuned tree ----
plt.figure(figsize=(12, 6))
plot_tree(best, max_depth=2, feature_names=X.columns,
          class_names=data.target_names, filled=True)
plt.show()
