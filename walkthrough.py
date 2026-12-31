"""Brief-based baseline. No course Sheet 3 source was supplied."""
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42


def iris():
    x, y = load_iris(return_X_y=True)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return x, y, list(cv.split(x, y))


def baseline():
    return {"Tree": DecisionTreeClassifier(random_state=SEED),
            "Forest": RandomForestClassifier(n_estimators=100, random_state=SEED)}


if __name__ == "__main__":
    x, y, folds = iris()
    train, val = folds[0]
    lines = [f"Iris {x.shape}, seed {SEED}, fold 1: {len(train)} train, {len(val)} validation"]
    for name, model in baseline().items():
        model.fit(x[train], y[train])
        lines.append(f"{name} accuracy: {model.score(x[val], y[val]):.6f}")
    result = "\n".join(lines) + "\n"
    print(result)
    (OUT / "baseline.txt").write_text(result, encoding="utf-8")
