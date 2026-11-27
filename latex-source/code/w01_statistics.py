# Week 1 : Measures of central tendency and dispersion
import statistics
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

data = [2, 4, 4, 4, 5, 5, 7, 9]

# ---- Central tendency ----
print("Mean   :", statistics.mean(data))
print("Median :", statistics.median(data))
print("Mode   :", statistics.mode(data))

# ---- Dispersion: population (divide by n), sample (divide by n-1) ----
print("Population variance:", statistics.pvariance(data))
print("Sample variance    :", round(statistics.variance(data), 3))
print("Population std dev :", statistics.pstdev(data))
print("Sample std dev     :", round(statistics.stdev(data), 3))

# ---- Effect of an outlier (100 added) ----
outlier = data + [100]
print("\nWith outlier -> mean:", round(statistics.mean(outlier), 2),
      " median:", statistics.median(outlier))

# ---- Real data: Iris petal length ----
petal = load_iris(as_frame=True).frame["petal length (cm)"]
print("\nIris petal length -> mean:", round(petal.mean(), 2),
      " median:", petal.median(), " std dev:", round(petal.std(), 2))

plt.hist(petal, bins=20, edgecolor="black")
plt.axvline(petal.mean(), color="red", label="mean")
plt.axvline(petal.median(), color="green", label="median")
plt.xlabel("Petal length (cm)")
plt.ylabel("Number of flowers")
plt.legend()
plt.show()
