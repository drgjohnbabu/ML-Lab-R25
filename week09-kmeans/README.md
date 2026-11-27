# Week 9 — K-Means Clustering

**Aim:** To implement K-Means clustering using scikit-learn and to choose the number of clusters by the elbow method.

**Data set:** Iris (built into scikit-learn)

**Theory, functions used and viva questions:** page 30 of the [lab manual](../ML_Lab_Manual_R25.pdf).

## Run the program

```bash
python w09_kmeans.py
```

## Files

| File | What it is |
|---|---|
| [`w09_kmeans.py`](w09_kmeans.py) | The program |
| [`output.txt`](output.txt) | Output printed by the program |
| [`w09_kmeans.png`](w09_kmeans.png) | Figure drawn by the program |

## Expected output

```text
Inertia for K = 1 to 8: [681.4, 152.3, 78.9, 57.2, 46.5, 39.0, 34.3, 30.1]

Centroids (cm):
   sep_len  sep_wid  pet_len  pet_wid
0     5.90     2.75     4.39     1.43
1     5.01     3.43     1.46     0.25
2     6.85     3.07     5.74     2.07

Species against cluster:
cluster      0   1   2
species               
setosa       0  50   0
versicolor  48   0   2
virginica   14   0  36
```

![Figure](w09_kmeans.png)
