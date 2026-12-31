# Plan before implementation

1. Load Iris and preserve a first-fold baseline for a single tree and a forest. Use seed 42 for every randomized operation.
2. Compare four classifiers on the same five stratified development folds. Save predictions, accuracy and macro F1. Compare each ensemble with the standalone tree. No separate final test claim.
3. Generate 27 fictional monthly records around three centers plus three unusual records. Scale visits and spending, fit K-means, Ward clustering and DBSCAN and save memberships, noise counts and means in original units.
4. Change only DBSCAN radius. Plot the raw features and PCA scores. Measure the reconstruction cost of dropping PC2.
5. Check scores, partition invariance, centers, noise and edge cases. Write two reports and a test table.

Dependencies: Python, NumPy for arrays and sampling, scikit-learn for models and metrics, Matplotlib for PNG plots.
