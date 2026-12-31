import numpy as np
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import f1_score
from walkthrough import SEED, OUT, iris, baseline


def classify():
    x, y, folds = iris()
    models = baseline()
    models["AdaBoost"] = AdaBoostClassifier(n_estimators=50, random_state=SEED)
    models["GradientBoosting"] = GradientBoostingClassifier(n_estimators=100, random_state=SEED)
    fold_id = np.zeros(len(y), int)
    for i, (_, val) in enumerate(folds, 1):
        fold_id[val] = i
    columns = [fold_id, y]
    scores = []
    for name, model in models.items():
        p = cross_val_predict(model, x, y, cv=folds)
        columns.append(p)
        for i, (_, v) in enumerate(folds, 1):
            scores.append([name, i, np.mean(y[v] == p[v]), f1_score(y[v], p[v], average="macro")])
        values = np.array([row[2:] for row in scores[-5:]])
        print(name, "mean accuracy, macro F1:", values.mean(axis=0), "errors:", sum(y != p))
    np.savetxt(OUT / "iris_predictions.csv", np.column_stack(columns), fmt="%d",
               delimiter=",", header="fold,true," + ",".join(models), comments="")
    np.savetxt(OUT / "folds.csv", scores, fmt="%s", delimiter=",",
               header="model,fold,accuracy,macro_f1", comments="")


if __name__ == "__main__":
    classify()
