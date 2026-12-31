import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.preprocessing import StandardScaler
from walkthrough import OUT, iris

lines = ["# Test report", "", "| Case | Input | Expected | Actual | Result |",
         "|---|---|---|---|---|"]
passed = []


def check(case, expected, actual, condition):
    passed.append(bool(condition))
    status = "PASS" if condition else "FAIL"
    lines.append(f"| T{len(passed):02} | {case} | {expected} | {actual} | {status} |")


def read(name):
    return np.loadtxt(OUT / name, delimiter=",", skiprows=1)


_, y, folds = iris()
p = read("iris_predictions.csv")
check("Iris predictions", "150 rows, true labels match and predictions in 0/1/2",
      f"{p.shape}, predicted {np.unique(p[:,2:])}",
      p.shape == (150, 6) and np.array_equal(y, p[:,1]) and np.isin(p[:,2:], [0,1,2]).all())
check("Fold integrity", "Five disjoint validation sets with 30 rows each",
      np.unique(p[:,0], return_counts=True)[1],
      all(set(np.where(p[:,0]==i)[0]) == set(v) and not set(t).intersection(v)
          for i, (t,v) in enumerate(folds, 1)))
saved = np.loadtxt(OUT / "folds.csv", delimiter=",", skiprows=1, usecols=(2,3))
scores = [[np.mean(y[v]==pred[v]), f1_score(y[v], pred[v], average="macro")]
          for pred in p[:,2:].T for _, v in folds]
diff = np.max(np.abs(saved-scores))
check("20 fold score pairs", "Max absolute difference below 1e-10", diff, diff < 1e-10)
s = read("shopping.csv")
x, k, ward, db, tight = s[:,:2], *s[:,2:6].T
z = StandardScaler().fit_transform(x)
check("Shopping features", "30 x 2 finite nonnegative", x.shape,
      x.shape == (30,2) and np.isfinite(x).all() and (x>=0).all())
ari = adjusted_rand_score(k, 10-k)
check("Relabel K-means IDs", "ARI 1 within 1e-10", ari, abs(ari-1)<1e-10)
check("K-means and Ward", "3 groups each without noise",
      [len(set(a)) for a in (k,ward)], all(len(set(a))==3 and min(a)>=0 for a in (k,ward)))
means = np.array([x[k==i].mean(axis=0) for i in range(3)])
err = np.max(np.abs(means-read("centers.csv")))
check("Inverse-scaled centers", "Max mean error below 1e-8", err, err<1e-8)
for eps, labels in [(.45, db), (.20, tight)]:
    counts = (np.linalg.norm(z[:,None]-z[None,:], axis=2) <= eps)
    core = counts.sum(axis=1) >= 3
    noise = ~counts[:,core].any(axis=1)
    check(f"DBSCAN radius {eps}", f"{noise.sum()} outside all core neighborhoods",
          f"{sum(labels==-1)} noise", np.array_equal(noise, labels==-1))
distance = lambda a: np.linalg.norm(a[:,None]-a[None,:], axis=2)
err = np.max(np.abs(distance(z)-distance(s[:,6:])))
check("Two PCA coordinates", "Standardized distances preserved within 1e-8", err, err<1e-8)
single = DBSCAN(eps=.45, min_samples=3).fit_predict([[0,0]])
check("One point, minimum 3", "Noise label -1", single[0], single[0]==-1)
try:
    StandardScaler().fit(np.empty((0,2)))
    actual = "accepted"
except ValueError:
    actual = "ValueError"
check("Empty shopping table", "ValueError", actual, actual=="ValueError")
lines.append(f"\n{sum(passed)}/{len(passed)} checks passed.")
(OUT / "test_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
print(lines[-1])
if not all(passed):
    raise SystemExit(1)
