# Week 9 : K-Means clustering (Iris data; species labels NOT used)
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans

# ---- Load: only the 4 measurements (cm); no target ----
data = load_iris(as_frame=True)
X = data.data

# ---- Elbow method: inertia for K = 1 to 8 ----
inertia = []
for k in range(1, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X)
    inertia.append(round(km.inertia_, 1))
print("Inertia for K = 1 to 8:", inertia)

# ---- K-Means with K = 3 ----
km = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = km.fit_predict(X)            # cluster number of each flower
names = ["sep_len", "sep_wid", "pet_len", "pet_wid"]   # short names
print("\nCentroids (cm):")
print(pd.DataFrame(km.cluster_centers_, columns=names).round(2))

# ---- Check only: compare the clusters with the true species ----
species = data.target_names[data.target]
print("\nSpecies against cluster:")
print(pd.crosstab(species, labels, rownames=["species"],
                  colnames=["cluster"]))

# ---- Plots: elbow curve and the clusters ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(range(1, 9), inertia, marker="o")
ax[0].set_xlabel("Number of clusters K")
ax[0].set_ylabel("Inertia")
ax[0].set_title("Elbow method")
ax[1].scatter(X["petal length (cm)"], X["petal width (cm)"], c=labels)
ax[1].scatter(km.cluster_centers_[:, 2], km.cluster_centers_[:, 3],
              marker="X", s=200, c="red", label="centroids")
ax[1].set_xlabel("Petal length (cm)")
ax[1].set_ylabel("Petal width (cm)")
ax[1].set_title("K-Means clusters (K = 3)")
ax[1].legend()
plt.show()
