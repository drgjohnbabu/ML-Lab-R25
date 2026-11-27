# Week 3 : Multiple linear regression -- house price prediction
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ---- Load: California Housing Prices (Kaggle; also on GitHub) ----
url = ("https://raw.githubusercontent.com/ageron/handson-ml2/"
       "master/datasets/housing/housing.csv")
data = pd.read_csv(url)            # or pd.read_csv("housing.csv")

# ---- Prepare: remove missing rows and the text column ----
data = data.dropna().drop(columns="ocean_proximity")
X = data.drop(columns="median_house_value")    # 8 features
y = data["median_house_value"]                 # target: price ($)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# ---- Train and test ----
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Intercept:", round(model.intercept_))
print(pd.Series(model.coef_, index=X.columns).round(2).to_string())
rmse = mean_squared_error(y_test, y_pred) ** 0.5
print("\nRMSE:", round(rmse), "dollars")
print("R2  :", round(r2_score(y_test, y_pred), 3))

plt.scatter(y_test, y_pred, s=4, alpha=0.4)
plt.plot([0, 500000], [0, 500000], color="red")   # perfect prediction
plt.xlabel("Actual price ($)")
plt.ylabel("Predicted price ($)")
plt.tight_layout()
plt.show()
