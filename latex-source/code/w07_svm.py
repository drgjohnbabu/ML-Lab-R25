# Week 7 : Support vector machine (SVM) and the kernel trick
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.inspection import DecisionBoundaryDisplay

# ---- Part 1 : linear SVM on two separable groups ----
X1, y1 = make_blobs(n_samples=60, centers=2, random_state=6)
X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.2, random_state=42)
svm = SVC(kernel="linear")
svm.fit(X1_train, y1_train)
print("Part 1 - linear SVM: test accuracy",
      round(svm.score(X1_test, y1_test), 3))
print("Support vectors:", len(svm.support_vectors_))

# ---- Part 2 : two rings -- not separable by a straight line ----
X2, y2 = make_circles(n_samples=300, factor=0.4, noise=0.1,
                      random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42)

linear = SVC(kernel="linear").fit(X_train, y_train)
poly = SVC(kernel="poly", degree=2).fit(X_train, y_train)
print("\nPart 2 - two rings: test accuracy")
print("Linear kernel    :", round(linear.score(X_test, y_test), 3))
print("Polynomial kernel:", round(poly.score(X_test, y_test), 3))

# ---- Plots ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
# boundary (solid) and margins (dashed) of the linear SVM
DecisionBoundaryDisplay.from_estimator(
    svm, X1, ax=ax[0], plot_method="contour", colors="k",
    levels=[-1, 0, 1], linestyles=["--", "-", "--"],
    response_method="decision_function")
ax[0].scatter(X1[:, 0], X1[:, 1], c=y1, cmap="coolwarm")
ax[0].scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1],
              s=150, facecolors="none", edgecolors="k")  # circled
ax[0].set_title("Linear SVM: boundary, margin, support vectors")

# regions predicted by the polynomial-kernel SVM
DecisionBoundaryDisplay.from_estimator(poly, X2, ax=ax[1], alpha=0.3,
                                       cmap="coolwarm",
                                       response_method="predict")
ax[1].scatter(X2[:, 0], X2[:, 1], c=y2, cmap="coolwarm", s=12)
ax[1].set_title("Polynomial kernel (degree 2)")
plt.show()
