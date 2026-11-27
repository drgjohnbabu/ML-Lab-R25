# Week 6 — K-Nearest Neighbours (KNN)

**Aim:** To implement the K-nearest neighbours classifier using scikit-learn, to study the effect of feature scaling, and to choose the number of neighbours *k* by cross-validation.

**Data set:** Wine (built into scikit-learn)

**Theory, functions used and viva questions:** page 20 of the [lab manual](../ML_Lab_Manual_R25.pdf).

## Run the program

```bash
python w06_knn.py
```

## Files

| File | What it is |
|---|---|
| [`w06_knn.py`](w06_knn.py) | The program |
| [`output.txt`](output.txt) | Output printed by the program |
| [`w06_k_accuracy.png`](w06_k_accuracy.png) | Figure drawn by the program |

## Expected output

```text
Without scaling, k = 5 : 0.806
With scaling,    k = 5 : 0.972
Best k = 11  test accuracy: 1.0
```

![Figure](w06_k_accuracy.png)
