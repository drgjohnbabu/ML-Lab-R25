# Week 6 : K-nearest neighbours (KNN) classifier
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# ---- Load: 178 wines, 13 chemical features, 3 classes ----
data = load_wine(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---- KNN on the original (unscaled) features, k = 5 ----
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
print("Without scaling, k = 5 :", round(knn.score(X_test, y_test), 3))

# ---- Scale every feature to mean 0, standard deviation 1 ----
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # learn mean and std
X_test_s = scaler.transform(X_test)         # apply the same scaling

knn.fit(X_train_s, y_train)
print("With scaling,    k = 5 :", round(knn.score(X_test_s, y_test), 3))

# ---- Choose k by 5-fold cross-validation on the training data ----
cv_acc = []
for k in range(1, 16):
    knn = KNeighborsClassifier(n_neighbors=k)
    cv_acc.append(cross_val_score(knn, X_train_s, y_train, cv=5).mean())
best_k = cv_acc.index(max(cv_acc)) + 1

knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train_s, y_train)
print("Best k =", best_k, " test accuracy:",
      round(knn.score(X_test_s, y_test), 3))

plt.plot(range(1, 16), cv_acc, marker="o")
plt.xlabel("Number of neighbours k")
plt.ylabel("Cross-validation accuracy")
plt.grid(True)
plt.show()
