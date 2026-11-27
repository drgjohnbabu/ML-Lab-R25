# Week 7 — Support Vector Machine and the Kernel Trick

**Aim:** To implement a support vector machine (SVM) using scikit-learn, and to classify data that is not linearly separable using the kernel trick.

**Data set:** Generated with make_blobs and make_circles

**Theory, functions used and viva questions:** page 23 of the [lab manual](../ML_Lab_Manual_R25.pdf).

## Run the program

```bash
python w07_svm.py
```

## Files

| File | What it is |
|---|---|
| [`w07_svm.py`](w07_svm.py) | The program |
| [`output.txt`](output.txt) | Output printed by the program |
| [`w07_svm.png`](w07_svm.png) | Figure drawn by the program |

## Expected output

```text
Part 1 - linear SVM: test accuracy 1.0
Support vectors: 3

Part 2 - two rings: test accuracy
Linear kernel    : 0.433
Polynomial kernel: 1.0
```

![Figure](w07_svm.png)
