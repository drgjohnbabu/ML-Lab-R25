# Week 8 — Naïve Bayes Classifier

**Aim:** To implement the Naïve Bayes classifier using scikit-learn and to classify iris flowers into their species.

**Data set:** Iris (built into scikit-learn)

**Theory, functions used and viva questions:** page 27 of the [lab manual](../ML_Lab_Manual_R25.pdf).

## Run the program

```bash
python w08_naive_bayes.py
```

## Files

| File | What it is |
|---|---|
| [`w08_naive_bayes.py`](w08_naive_bayes.py) | The program |
| [`output.txt`](output.txt) | Output printed by the program |
| [`w08_confusion.png`](w08_confusion.png) | Figure drawn by the program |

## Expected output

```text
Prior P(class): [0.333 0.333 0.333]

Mean of each feature in each class:
            sep_len  sep_wid  pet_len  pet_wid
setosa         4.99     3.41     1.48     0.25
versicolor     5.93     2.75     4.25     1.32
virginica      6.61     2.98     5.58     2.04

P(class | flower) for the first 3 test flowers:
[[1.    0.    0.   ]
 [0.    0.088 0.912]
 [0.    1.    0.   ]]
Predicted: [0 2 1]   Actual: [0 2 1]
Accuracy: 0.967
```

![Figure](w08_confusion.png)
