# Week 0 : The machine learning workflow (Iris data set)
# Step 1 : Import the libraries
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Step 2 : Load the data set; feature X and target y
data = load_iris(as_frame=True).frame
X = data[["petal length (cm)"]]     # feature ([[ ]] keeps a table)
y = data["petal width (cm)"]          # target

# Step 3 : Split into training (80%) and testing (20%) data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Step 4 : Choose a model
model = LinearRegression()

# Step 5 : Train the model
model.fit(X_train, y_train)

# Step 6 : Test the model
y_pred = model.predict(X_test)

# Step 7 : Evaluate the model
mae = mean_absolute_error(y_test, y_pred)

# Step 8 : Display the results
print("Slope     :", round(model.coef_[0], 3))
print("Intercept :", round(model.intercept_, 3))
print("Mean absolute error:", round(mae, 3), "cm")

plt.scatter(X_test, y_test, label="testing data")
plt.plot(X_test, y_pred, color="red", label="learned line")
plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.legend()
plt.show()
