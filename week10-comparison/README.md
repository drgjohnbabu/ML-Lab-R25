# Week 10 — Performance Analysis of Classifiers

**Aim:** To compare the performance of five classification algorithms on the breast cancer data set using accuracy, precision, recall and F1-score.

**Data set:** Breast Cancer Wisconsin (built into scikit-learn)

**Theory, functions used and viva questions:** page 34 of the [lab manual](../ML_Lab_Manual_R25.pdf).

## Run the program

```bash
python w10_comparison.py
```

## Files

| File | What it is |
|---|---|
| [`w10_comparison.py`](w10_comparison.py) | The program |
| [`output.txt`](output.txt) | Output printed by the program |
| [`w10_comparison.png`](w10_comparison.png) | Figure drawn by the program |

## Expected output

```text
              Model  Accuracy  Precision  Recall    F1
Logistic Regression     0.965      0.975   0.929 0.951
      Decision Tree     0.930      0.905   0.905 0.905
                KNN     0.956      0.974   0.905 0.938
                SVM     0.974      1.000   0.929 0.963
        Naive Bayes     0.921      0.923   0.857 0.889
```

![Figure](w10_comparison.png)
