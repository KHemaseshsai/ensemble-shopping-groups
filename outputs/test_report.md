# Test report

| Case | Input | Expected | Actual | Result |
|---|---|---|---|---|
| T01 | Iris predictions | 150 rows, true labels match and predictions in 0/1/2 | (150, 6), predicted [0. 1. 2.] | PASS |
| T02 | Fold integrity | Five disjoint validation sets with 30 rows each | [30 30 30 30 30] | PASS |
| T03 | 20 fold score pairs | Max absolute difference below 1e-10 | 0.0 | PASS |
| T04 | Shopping features | 30 x 2 finite nonnegative | (30, 2) | PASS |
| T05 | Relabel K-means IDs | ARI 1 within 1e-10 | 1.0 | PASS |
| T06 | K-means and Ward | 3 groups each without noise | [3, 3] | PASS |
| T07 | Inverse-scaled centers | Max mean error below 1e-8 | 4.440892098500626e-16 | PASS |
| T08 | DBSCAN radius 0.45 | 3 outside all core neighborhoods | 3 noise | PASS |
| T09 | DBSCAN radius 0.2 | 4 outside all core neighborhoods | 4 noise | PASS |
| T10 | Two PCA coordinates | Standardized distances preserved within 1e-8 | 1.2453924003175132e-10 | PASS |
| T11 | One point, minimum 3 | Noise label -1 | -1 | PASS |
| T12 | Empty shopping table | ValueError | ValueError | PASS |

12/12 checks passed.
