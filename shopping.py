import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from walkthrough import SEED, OUT


def generate():
    rng = np.random.default_rng(SEED)
    centers = [(3, 1200), (9, 5500), (17, 3200)]
    samples = [rng.normal(c, (1.1, 350), (9, 2)) for c in centers]
    return np.vstack([*samples, [[1, 7200], [20, 500], [22, 7600]]]).round().astype(int)


def shopping():
    x = generate()
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    km = KMeans(n_clusters=3, n_init=20, random_state=SEED)
    labels = {"K-means": km.fit_predict(z),
              "Ward": AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(z)}
    for eps in (0.45, 0.20):
        labels[f"DBSCAN {eps:.2f}"] = DBSCAN(eps=eps, min_samples=3).fit_predict(z)
    means = []
    for name, ids in labels.items():
        print(name, "noise", sum(ids == -1), "ARI vs K-means", adjusted_rand_score(labels["K-means"], ids))
        for group in sorted(set(ids) - {-1}):
            subset = x[ids == group]
            means.append([name, group, len(subset), *subset.mean(axis=0)])
            print(name, "group", group, "size", len(subset), "mean", subset.mean(axis=0))
    np.savetxt(OUT / "means.csv", means, fmt="%s", delimiter=",",
               header="method,id,count,visits,spend_INR", comments="")
    np.savetxt(OUT / "centers.csv", scaler.inverse_transform(km.cluster_centers_),
               delimiter=",", header="visits,spend_INR", comments="")
    pca = PCA(n_components=2)
    coords = pca.fit_transform(z)
    for n in (1, 2):
        restored = coords[:, :n] @ pca.components_[:n] + pca.mean_
        print(n, "PCs retained variance", pca.explained_variance_ratio_[:n].sum(),
              "standardized MSE", np.mean((restored-z)**2))
    np.savetxt(OUT / "shopping.csv", np.column_stack([x, *labels.values(), coords]),
               delimiter=",", fmt=["%d"]*6+["%.10f"]*2, comments="",
               header="visits,spend_INR," + ",".join(labels) + ",PC1,PC2")
    return x, labels, coords, pca.explained_variance_ratio_


if __name__ == "__main__":
    shopping()
