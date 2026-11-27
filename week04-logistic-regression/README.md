# Week 4 — Logistic Regression

**Aim:** To implement logistic regression using scikit-learn to classify breast tumours as malignant or benign, and to evaluate it with the confusion matrix, accuracy, precision and recall.

**Data set:** Breast Cancer Wisconsin (built into scikit-learn)

**Theory, functions used and viva questions:** page 14 of the [lab manual](../ML_Lab_Manual_R25.pdf).

## Run the program

```bash
python w04_logistic_regression.py
```

## Files

| File | What it is |
|---|---|
| [`w04_logistic_regression.py`](w04_logistic_regression.py) | The program |
| [`output.txt`](output.txt) | Output printed by the program |
| [`w04_confusion.png`](w04_confusion.png) | Figure drawn by the program |

## Expected output

```text
P(malignant), first 5: [0.    1.    0.005 0.705 0.853]
Predicted class      : [0 1 0 1 1]

Accuracy : 0.939
Precision: 0.973
Recall   : 0.857
```

![Figure](w04_confusion.png)
