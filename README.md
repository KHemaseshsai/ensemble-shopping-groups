# Ensemble learning and fictional shopping groups

Compare four models for known Iris labels and explore structure in 30 unlabeled monthly shopping records. The two questions require different evidence.

- [Classification report](classification_report.md) — AdaBoost made six errors, one fewer than the single tree. Five-fold results alone do not establish a reliable winner.
- [Clustering report](clustering_report.md) — K-means and Ward agreed. A smaller DBSCAN radius fragmented one group. These synthetic patterns cannot validate real retail segments.

The course Sheet 3 was unavailable. walkthrough.py reproduces a first-fold tree and forest baseline from the supplied brief. Exact Sheet 3 equivalence remains unverified.

## Setup and execution

Extract the ZIP and open a terminal inside shopping-ensembles. Tested on Python 3.12.16. Install packages once. No dataset download, GPU or notebook is needed.

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

Linux or macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

Read PLAN.md for the original design. The runner executes walkthrough.py, classification.py, shopping.py, plots.py and checks.py in sequence. It prints metrics and ends with 12/12 checks passed. The original first_run.txt is preserved. The Markdown reports describe the supplied seed and settings. If you change them, compare newly generated outputs before revising the reports.

## Inputs and evidence

Iris comes from scikit-learn's built-in load_iris dataset. Shopping records are self-created using NumPy default_rng(42). Nine rows per center (3,1200), (9,5500), (17,3200) use independent normal draws with standard deviations 1.1 visits and INR 350. Values are rounded to integers. Three unusual records are appended. No labels from the generator enter clustering.

In outputs/ see first_run.txt and baseline.txt for the first fold, classification.txt and clustering.txt for execution logs, folds.csv and iris_predictions.csv for scores and labels, shopping.csv for the original inputs and projections, means.csv and centers.csv for summaries, and clusters.png and pca.png for plots. The [test report](outputs/test_report.md) includes a single isolated point and empty input. The runner exits with an error if a check fails.

## References

- [Clustering assumptions](https://scikit-learn.org/stable/modules/clustering.html)
- [Ensemble methods](https://scikit-learn.org/stable/modules/ensemble.html)
- [Comparing clustering algorithms](https://scikit-learn.org/stable/auto_examples/cluster/plot_cluster_comparison.html)
- [Scikit-learn repository](https://github.com/scikit-learn/scikit-learn)
- [NumPy random generator](https://numpy.org/doc/stable/reference/random/generator.html)
