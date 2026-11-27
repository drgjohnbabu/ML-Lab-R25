# Week 5 — Decision Tree and Parameter Tuning

**Aim:** To implement a decision tree classifier using scikit-learn and to improve it by parameter tuning with grid search and cross-validation.

**Data set:** Breast Cancer Wisconsin (built into scikit-learn)

**Theory, functions used and viva questions:** page 17 of the [lab manual](../ML_Lab_Manual_R25.pdf).

## Run the program

```bash
python w05_decision_tree.py
```

## Files

| File | What it is |
|---|---|
| [`w05_decision_tree.py`](w05_decision_tree.py) | The program |
| [`output.txt`](output.txt) | Output printed by the program |
| [`w05_tree.png`](w05_tree.png) | Figure drawn by the program |

## Expected output

```text
Default tree -> depth: 7  train acc: 1.0  test acc: 0.912

Best parameters:
{'criterion': 'gini', 'max_depth': 4, 'min_samples_split': 2}
Tuned tree   -> depth: 4  train acc: 0.987  test acc: 0.939
```

![Figure](w05_tree.png)
