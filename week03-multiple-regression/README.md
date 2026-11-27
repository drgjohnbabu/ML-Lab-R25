# Week 3 — Multiple Linear Regression

**Aim:** To implement multiple linear regression using scikit-learn to predict house prices from the California Housing Prices data set.

**Data set:** California Housing Prices (downloaded from the internet; offline copy `housing.csv` included)

**Theory, functions used and viva questions:** page 11 of the [lab manual](../ML_Lab_Manual_R25.pdf).

## Run the program

```bash
python w03_multiple_regression.py
```

## Files

| File | What it is |
|---|---|
| [`w03_multiple_regression.py`](w03_multiple_regression.py) | The program |
| [`output.txt`](output.txt) | Output printed by the program |
| [`w03_actual_vs_pred.png`](w03_actual_vs_pred.png) | Figure drawn by the program |
| [`housing.csv`](housing.csv) | Offline copy of the data set (use it if there is no internet) |

## Expected output

```text
Intercept: -3569675
longitude            -42546.71
latitude             -42336.04
housing_median_age     1155.10
total_rooms              -8.44
total_bedrooms          115.83
population              -36.76
households               41.64
median_income         40293.28

RMSE: 70156 dollars
R2  : 0.64
```

![Figure](w03_actual_vs_pred.png)
