# Shopping groups | What changed when distance changed?

K-means and Ward assigned all 30 records to the same three groups. DBSCAN at radius 0.45 left three isolated records unassigned. These patterns describe fictional data designed around three centers. They do not establish real customer categories.

![Four comparisons in monthly visits and rupees](outputs/clusters.png)

## Method and original units

We standardized both columns to mean zero and unit population variance. Otherwise a difference of hundreds of rupees would dominate differences of a few visits. All methods use Euclidean geometry on the same scaled rows. The figure shows original units.

K-means minimizes squared distances to three centers (20 starts, seed 42). Ward merges groups to limit the increase in within-group squared deviations, stopping at three. DBSCAN uses local density with a minimum of three points including the point itself. It can assign noise (−1) and does not require a target group count.

| Method | Count | Mean visits | Mean monthly spend (INR) |
|---|---:|---:|---:|
| K-means and Ward | 9 | 3.11 | 1,103.22 |
| K-means and Ward | 11 | 9.91 | 5,828.64 |
| K-means and Ward | 10 | 17.20 | 2,979.30 |
| DBSCAN 0.45 | 9 | 3.11 | 1,103.22 |
| DBSCAN 0.45 | 9 | 9.56 | 5,479.44 |
| DBSCAN 0.45 | 9 | 16.89 | 3,254.78 |

K-means centers were inverse-transformed. Ward and DBSCAN rows show arithmetic means of assigned records. Noise is excluded. Group numbers have no ranking. For example, the low-visit group carries ID 2 in K-means and ID 1 in Ward. Their adjusted Rand index is 1.0, indicating identical partitions even with different IDs. This measures agreement, not predictive accuracy.

The records (1, 7200), (20, 500) and (22, 7600) are isolated at radius 0.45. Assigning the 20-visit record with INR 500 spending pulls the high-visit mean down from INR 3,254.78 to INR 2,979.30.

## Controlled variation

Only the radius changed from 0.45 to 0.20. Noise rose from 3 to 4 records and the cluster count increased from 3 to 4. The low-visit group split into sets of five and three, with (1, 744) losing its connection. The two other nine-point groups remained intact. This sensitivity makes the exact group count uncertain.

## PCA representation

![PC1 and PC2 with DBSCAN assignments](outputs/pca.png)

PCA was fitted to the same standardized inputs for visualization. PC1 retains 64.50% of the variance and PC2 retains 35.50%. Keeping both preserves all pairwise distances within numerical tolerance and rotates the view without reducing dimension. Dropping PC2 reduces two measurements to one but raises reconstruction mean squared error from effectively zero to 0.3550 in standardized units. The two dense groups near PC1 = 1 separate vertically, so a one-axis view hides a useful distinction.

[Coordinates and assignments](outputs/shopping.csv) · [All group means](outputs/means.csv)
