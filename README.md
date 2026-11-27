# Machine Learning Laboratory (2505407) — R25

**II B.Tech II Semester · Department of CSE (AI & ML)**<br>
**Anurag Engineering College (Autonomous), Kodad**

Prepared by **Dr. G. John Babu**, Associate Professor

---

## Lab manual

📘 **[ML_Lab_Manual_R25.pdf](ML_Lab_Manual_R25.pdf)** — download it, then write the Aim, Theory, Program and Viva Questions of each week in your observation notebook before coming to the lab.

## Experiments

| Week | Experiment | Program | Manual page |
|:---:|---|---|:---:|
| 0 | [The Machine Learning Workflow](week00-ml-workflow/) | [`w00_workflow.py`](week00-ml-workflow/w00_workflow.py) | 1 |
| 1 | [Central Tendency and Dispersion](week01-statistics/) | [`w01_statistics.py`](week01-statistics/w01_statistics.py) | 5 |
| 2 | [Simple Linear Regression](week02-linear-regression/) | [`w02_linear_regression.py`](week02-linear-regression/w02_linear_regression.py) | 8 |
| 3 | [Multiple Linear Regression](week03-multiple-regression/) | [`w03_multiple_regression.py`](week03-multiple-regression/w03_multiple_regression.py) | 11 |
| 4 | [Logistic Regression](week04-logistic-regression/) | [`w04_logistic_regression.py`](week04-logistic-regression/w04_logistic_regression.py) | 14 |
| 5 | [Decision Tree and Parameter Tuning](week05-decision-tree/) | [`w05_decision_tree.py`](week05-decision-tree/w05_decision_tree.py) | 17 |
| 6 | [K-Nearest Neighbours (KNN)](week06-knn/) | [`w06_knn.py`](week06-knn/w06_knn.py) | 20 |
| 7 | [Support Vector Machine and the Kernel Trick](week07-svm/) | [`w07_svm.py`](week07-svm/w07_svm.py) | 23 |
| 8 | [Naïve Bayes Classifier](week08-naive-bayes/) | [`w08_naive_bayes.py`](week08-naive-bayes/w08_naive_bayes.py) | 27 |
| 9 | [K-Means Clustering](week09-kmeans/) | [`w09_kmeans.py`](week09-kmeans/w09_kmeans.py) | 30 |
| 10 | [Performance Analysis of Classifiers](week10-comparison/) | [`w10_comparison.py`](week10-comparison/w10_comparison.py) | 34 |

Each week's folder has the program, the output it prints, the figure it draws, and a short README.

## Setting up your computer

1. Install **Python 3.10 or later** from [python.org](https://www.python.org/downloads/). On Windows, tick **"Add Python to PATH"** during installation.
2. Install the libraries (once):

   ```bash
   pip install -r requirements.txt
   ```

3. Run any program from its folder, for example:

   ```bash
   cd week02-linear-regression
   python w02_linear_regression.py
   ```

## Getting the programs

- **One program:** open the `.py` file on GitHub and click the **Download raw file** button (↓).
- **Everything:** click the green **Code** button → **Download ZIP**, or

  ```bash
  git clone https://github.com/drgjohnbabu/ML-Lab-R25.git
  ```

> Copy programs from the `.py` files, not from the PDF — copying from a PDF loses the indentation that Python needs.

## Repository layout

```text
ML-Lab-R25/
├── ML_Lab_Manual_R25.pdf     lab manual
├── requirements.txt          libraries to install
├── week00-ml-workflow/       one folder per week: program, output, figure
├── ...
├── week10-comparison/
└── latex-source/             LaTeX source of the manual (for faculty)
```
