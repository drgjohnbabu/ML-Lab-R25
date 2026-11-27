# Week 2 : Simple linear regression (diabetes data set)
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ---- Load: feature = BMI, target = disease progression ----
data = load_diabetes(as_frame=True, scaled=False).frame
X = data[["bmi"]]
y = data["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# ---- Train and test ----
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Slope b1    :", round(model.coef_[0], 2))
print("Intercept b0:", round(model.intercept_, 2))

# ---- Check with the least-squares formulas ----
x, t = X_train["bmi"], y_train
dx, dt = x - x.mean(), t - t.mean()        # deviations from the means
b1 = (dx * dt).sum() / (dx ** 2).sum()
b0 = t.mean() - b1 * x.mean()
print("Formula     : b1 =", round(b1, 2), "  b0 =", round(b0, 2))

# ---- Evaluate ----
print("MSE:", round(mean_squared_error(y_test, y_pred), 1))
print("R2 :", round(r2_score(y_test, y_pred), 3))

plt.scatter(X_test, y_test, label="testing data")
plt.plot(X_test, y_pred, color="red", label="regression line")
plt.xlabel("Body mass index")
plt.ylabel("Disease progression")
plt.legend()
plt.show()
