"""Unit 3 - Mixture models and EM, PCA, clustering (core algorithms implemented in NumPy).

Question: without any labels, do the 18 defect features fall into natural groups that match
the five defect types?  PCA (choosing the latent dimension), K-means (Lloyd), Gaussian mixture
fitted by EM (number of components by BIC), and agglomerative hierarchical clustering (Ward).
Evaluated against the true types with ARI, NMI and purity, and internally with silhouette.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from common import FEATURES, SEED, TYPES, Standardiser, load, plt, save_fig, save_results, splits

df = load()
train, val, test = splits(df)
LOGF = ("area_mm2", "length_mm", "width_mm", "aspect_ratio", "perimeter_mm")
def X(d):
    X = d[FEATURES].values.astype(float).copy()
    for f in LOGF: j = FEATURES.index(f); X[:, j] = np.log(X[:, j])
    return X
sc = Standardiser().fit(X(train))
Ztr, Zte = sc.transform(X(train)), sc.transform(X(test))
ytr = np.array([TYPES.index(t) for t in train.defect_type]); yte = np.array([TYPES.index(t) for t in test.defect_type])
R = {}

# ---------------- PCA by eigen-decomposition of the covariance matrix
C = np.cov(Ztr.T)
eigval, eigvec = np.linalg.eigh(C)
order = np.argsort(eigval)[::-1]; eigval, eigvec = eigval[order], eigvec[:, order]
evr = eigval / eigval.sum(); cum = np.cumsum(evr)
k90 = int(np.searchsorted(cum, 0.90) + 1)
kaiser = int(np.sum(eigval > 1))
R["pca"] = {"explained_variance_ratio": evr.round(4).tolist(), "cumulative": cum.round(4).tolist(),
            "k_90pct": k90, "k_kaiser_eigenvalue_gt_1": kaiser,
            "pc1_top_loadings": sorted(zip(FEATURES, eigvec[:, 0].round(3).tolist()), key=lambda t: -abs(t[1]))[:5],
            "pc2_top_loadings": sorted(zip(FEATURES, eigvec[:, 1].round(3).tolist()), key=lambda t: -abs(t[1]))[:5]}
W = eigvec[:, :k90]
Ytr, Yte = Ztr @ W, Zte @ W


# ---------------- K-means (Lloyd's algorithm, k-means++ initialisation, best of 10 restarts)
def kmeans(Y, k, seed, iters=300):
    r = np.random.default_rng(seed)
    cent = [Y[r.integers(len(Y))]]
    for _ in range(1, k):
        d2 = np.min(((Y[:, None] - np.array(cent)[None]) ** 2).sum(-1), 1)
        cent.append(Y[r.choice(len(Y), p=d2 / d2.sum())])
    cent = np.array(cent)
    for _ in range(iters):
        lab = np.argmin(((Y[:, None] - cent[None]) ** 2).sum(-1), 1)
        new = np.array([Y[lab == j].mean(0) if np.any(lab == j) else cent[j] for j in range(k)])
        if np.allclose(new, cent): break
        cent = new
    J = float(((Y - cent[lab]) ** 2).sum())
    return lab, cent, J
def kmeans_best(Y, k, restarts=10):
    return min((kmeans(Y, k, SEED + s) for s in range(restarts)), key=lambda t: t[2])


# ---------------- Gaussian mixture by EM (full covariances)
def gmm_em(Y, k, seed, iters=500, tol=1e-6):
    n, d = Y.shape
    lab, cent, _ = kmeans(Y, k, seed)
    pi = np.array([np.mean(lab == j) for j in range(k)]) + 1e-6; pi /= pi.sum()
    mu = cent.copy(); S = np.array([np.cov(Y[lab == j].T) + 1e-3 * np.eye(d) if np.sum(lab == j) > d else np.cov(Y.T) for j in range(k)])
    ll_old = -np.inf
    for it in range(iters):
        # E-step: responsibilities gamma(z_nk) computed in log space
        logp = np.empty((n, k))
        for j in range(k):
            L = np.linalg.cholesky(S[j]); diff = np.linalg.solve(L, (Y - mu[j]).T)
            logp[:, j] = np.log(pi[j]) - 0.5 * (diff ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)
        m = logp.max(1, keepdims=True); lse = m[:, 0] + np.log(np.exp(logp - m).sum(1))
        g = np.exp(logp - lse[:, None]); ll = float(lse.sum())
        # M-step
        Nk = g.sum(0) + 1e-10
        pi = Nk / n; mu = (g.T @ Y) / Nk[:, None]
        S = np.array([((g[:, j, None] * (Y - mu[j])).T @ (Y - mu[j])) / Nk[j] + 1e-4 * np.eye(d) for j in range(k)])
        if ll - ll_old < tol * abs(ll): break
        ll_old = ll
    n_par = (k - 1) + k * d + k * d * (d + 1) / 2
    return {"labels": g.argmax(1), "ll": ll, "bic": -2 * ll + n_par * np.log(n), "iters": it + 1, "pi": pi, "mu": mu, "S": S}
def gmm_predict(Y, model):
    k = len(model["pi"]); logp = np.empty((len(Y), k))
    for j in range(k):
        L = np.linalg.cholesky(model["S"][j]); diff = np.linalg.solve(L, (Y - model["mu"][j]).T)
        logp[:, j] = np.log(model["pi"][j]) - 0.5 * (diff ** 2).sum(0) - np.log(np.diag(L)).sum()
    return logp.argmax(1)


def purity(y, lab):
    return float(sum(np.bincount(y[lab == c]).max() for c in np.unique(lab)) / len(y))
def evaluate(y, lab, Y):
    return {"ARI": float(adjusted_rand_score(y, lab)), "NMI": float(normalized_mutual_info_score(y, lab)),
            "purity": purity(y, lab), "silhouette": float(silhouette_score(Y, lab)) if len(np.unique(lab)) > 1 else None}


ks = list(range(2, 11))
km_J, km_sil, gmm_bic = [], [], []
for k in ks:
    lab, cent, J = kmeans_best(Ytr, k); km_J.append(J); km_sil.append(float(silhouette_score(Ytr, lab)))
    gmm_bic.append(min((gmm_em(Ytr, k, SEED + s) for s in range(3)), key=lambda m: m["bic"])["bic"])
k_sil = ks[int(np.argmax(km_sil))]; k_bic = ks[int(np.argmin(gmm_bic))]
R["model_selection"] = {"k": ks, "kmeans_distortion": km_J, "kmeans_silhouette": km_sil, "gmm_bic": gmm_bic,
                        "k_best_silhouette": k_sil, "k_best_bic": k_bic}

results = {}
# all methods at k = 5 (the number of defect types) for a like-for-like comparison, plus the data-chosen k
lab_km, cent_km, _ = kmeans_best(Ytr, 5)
te_km = np.argmin(((Yte[:, None] - cent_km[None]) ** 2).sum(-1), 1)
results["K-means (k=5)"] = {"train": evaluate(ytr, lab_km, Ytr), "test": evaluate(yte, te_km, Yte)}
gm5 = min((gmm_em(Ytr, 5, SEED + s) for s in range(5)), key=lambda m: m["bic"])
results["GMM-EM (k=5)"] = {"train": evaluate(ytr, gm5["labels"], Ytr), "test": evaluate(yte, gmm_predict(Yte, gm5), Yte), "em_iterations": gm5["iters"]}
gmb = min((gmm_em(Ytr, k_bic, SEED + s) for s in range(5)), key=lambda m: m["bic"])
results[f"GMM-EM (k={k_bic}, BIC)"] = {"train": evaluate(ytr, gmb["labels"], Ytr), "test": evaluate(yte, gmm_predict(Yte, gmb), Yte)}
Z = linkage(Ytr, method="ward")
lab_h = fcluster(Z, 5, criterion="maxclust") - 1
cent_h = np.array([Ytr[lab_h == j].mean(0) for j in range(5)])
results["Hierarchical Ward (k=5)"] = {"train": evaluate(ytr, lab_h, Ytr), "test": evaluate(yte, np.argmin(((Yte[:, None] - cent_h[None]) ** 2).sum(-1), 1), Yte)}
Zs = linkage(Ytr, method="single"); lab_s = fcluster(Zs, 5, criterion="maxclust") - 1
results["Hierarchical single link (k=5)"] = {"train": evaluate(ytr, lab_s, Ytr)}
# without PCA (all 18 standardised features) for K-means, to show the effect of PCA
lab_raw, _, _ = kmeans_best(Ztr, 5)
results["K-means, no PCA (k=5)"] = {"train": evaluate(ytr, lab_raw, Ztr)}
R["clustering"] = results
R["contingency_gmm5_train"] = [[int(np.sum((ytr == t) & (gm5["labels"] == c))) for c in range(5)] for t in range(5)]
R["contingency_kmeans5_train"] = [[int(np.sum((ytr == t) & (lab_km == c))) for c in range(5)] for t in range(5)]
for n, r in results.items():
    print(f"{n:34s}", {k: round(v, 3) for k, v in r["train"].items() if v is not None}, "test" in r and {k: round(v, 3) for k, v in r["test"].items() if v is not None})
print("k90", k90, "kaiser", kaiser, "k_sil", k_sil, "k_bic", k_bic)

# ---------------- figures
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
ax[0].bar(range(1, 19), evr, color="#93c5fd"); ax[0].plot(range(1, 19), cum, "o-", color="#1d4ed8", ms=3)
ax[0].axhline(0.9, ls="--", color="#dc2626", lw=1); ax[0].axvline(k90, ls=":", color="#dc2626")
ax[0].set_xlabel("principal component"); ax[0].set_ylabel("explained variance"); ax[0].set_title(f"PCA scree: {k90} PCs keep 90 %")
ax[1].plot(ks, km_J, "o-"); ax[1].set_xlabel("k"); ax[1].set_ylabel("distortion J"); ax[1].set_title("K-means elbow")
a2 = ax[1].twinx(); a2.plot(ks, km_sil, "s--", color="#d97706"); a2.set_ylabel("silhouette", color="#d97706"); a2.grid(False)
ax[2].plot(ks, gmm_bic, "o-", color="#059669"); ax[2].axvline(k_bic, ls=":", color="#dc2626"); ax[2].set_xlabel("components K"); ax[2].set_ylabel("BIC"); ax[2].set_title(f"GMM: BIC minimum at K = {k_bic}")
save_fig(fig, "u3_model_selection")

fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
for t in range(5):
    ax[0].scatter(Ytr[ytr == t, 0], Ytr[ytr == t, 1], s=5, alpha=0.6, label=TYPES[t])
ax[0].legend(fontsize=6, markerscale=2); ax[0].set_title("True defect types"); ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2")
for c in range(5): ax[1].scatter(Ytr[lab_km == c, 0], Ytr[lab_km == c, 1], s=5, alpha=0.6)
ax[1].set_title(f"K-means, ARI {results['K-means (k=5)']['train']['ARI']:.2f}"); ax[1].set_xlabel("PC1")
for c in range(5): ax[2].scatter(Ytr[gm5['labels'] == c, 0], Ytr[gm5['labels'] == c, 1], s=5, alpha=0.6)
ax[2].set_title(f"GMM-EM, ARI {results['GMM-EM (k=5)']['train']['ARI']:.2f}"); ax[2].set_xlabel("PC1")
save_fig(fig, "u3_clusters_pca")

fig, ax = plt.subplots(figsize=(9, 3))
dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, color_threshold=Z[-5, 2], no_labels=True)
ax.set_title("Ward dendrogram (last 30 merges); cut at 5 clusters"); ax.set_ylabel("merge distance"); ax.grid(False)
save_fig(fig, "u3_dendrogram")
save_results("unit3", R)
