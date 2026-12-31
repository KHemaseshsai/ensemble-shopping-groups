# Iris classification | Five-fold development results

AdaBoost made one fewer error than the standalone tree. The random forest made one more. The difference is too small to establish a general advantage.

## Design

Each Iris row has four measurements in centimetres (sepal length and width, petal length and width) and one species label. There are 50 examples each of setosa, versicolor and virginica. The models use the same five shuffled stratified folds with seed 42. In each fold the model trains on 120 rows and predicts the other 30. No scaling is needed for these threshold splits. Each row receives one out-of-fold prediction.

| Model | Mean accuracy | Mean macro F1 | Errors / 150 | Accuracy change vs tree |
|---|---:|---:|---:|---:|
| Decision tree | 95.33% | 0.95312 | 7 | baseline |
| Random forest | 94.67% | 0.94643 | 8 | −0.67 pp |
| AdaBoost | 96.00% | 0.95980 | 6 | +0.67 pp |
| Gradient boosting | 95.33% | 0.95312 | 7 | 0.00 pp |

Accuracy is the fraction correct. Macro F1 weights species equally. Both are averaged over folds. Percentage-point differences use unrounded values.

## Model settings and interpretation

All four use random_state=42 with scikit-learn 1.8.0 defaults unless specified. The single estimator is an unrestricted Gini tree. The forest averages 100 bootstrap trees using square-root feature sampling. AdaBoost uses up to 50 depth-one trees with learning rate 1. Gradient boosting uses 100 stages, depth 3 and learning rate 0.1.

The forest lost one correct prediction on fold 1. AdaBoost gained its one correct prediction on fold 4, scoring 30/30 against the tree's 29/30. Every model got 27/30 on fold 5. These are development results from one fold assignment. A fresh test set would be needed for an independent estimate after choosing a model.

[Fold metrics](outputs/folds.csv) · [Predictions in original row order](outputs/iris_predictions.csv)
