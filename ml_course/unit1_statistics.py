"""Unit 1 - Introduction: dataset loading, summary statistics, probability, Bayes rule,
covariance and polynomial curve fitting on the WaferSense Defect Feature Dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import FEATURES, TYPES, VERDICTS, load, plt, save_fig, save_results, splits

df = load()
train, val, test = splits(df)
R = {}

# ---- 1. load / view / summary statistics (Practice 1 & 2)
R["shape"] = list(df.shape)
R["missing_values"] = int(df.isna().sum().sum())
R["split_sizes"] = df.split.value_counts().to_dict()
R["dtypes"] = {"numeric_features": len(FEATURES), "categorical_targets": 2, "identifiers": 4}
desc = df[FEATURES].describe(percentiles=[0.25, 0.5, 0.75]).T
R["summary"] = desc[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(4).to_dict(orient="index")

# ---- 2. probability: priors, conditional probabilities, Bayes rule, independence
pt = df.defect_type.value_counts(normalize=True).reindex(TYPES)
pv = df.verdict.value_counts(normalize=True).reindex(VERDICTS)
R["P_type"], R["P_verdict"] = pt.round(4).to_dict(), pv.round(4).to_dict()
cond = pd.crosstab(df.defect_type, df.verdict, normalize="index").reindex(index=TYPES, columns=VERDICTS).fillna(0)
R["P_verdict_given_type"] = cond.round(4).to_dict(orient="index")
# Bayes rule: P(type | bright) where bright = contrast > 0 (defect lighter than its surroundings)
bright = df.contrast > 0
lik = df.groupby("defect_type").apply(lambda g: (g.contrast > 0).mean()).reindex(TYPES)
evidence = float((lik * pt).sum())
post = (lik * pt / evidence)
direct = df[bright].defect_type.value_counts(normalize=True).reindex(TYPES).fillna(0)
R["bayes_bright"] = {"P_bright_given_type": lik.round(4).to_dict(), "P_bright": round(evidence, 4),
                     "posterior_bayes": post.round(4).to_dict(), "posterior_counted": direct.round(4).to_dict()}
# independence check: is SCRAP independent of being near the device edge?
near = df.edge_distance < 0.12
p_s, p_n, p_sn = (df.verdict == "SCRAP").mean(), near.mean(), ((df.verdict == "SCRAP") & near).mean()
R["independence_scrap_edge"] = {"P_scrap": round(p_s, 4), "P_near_edge": round(p_n, 4),
                                "P_scrap_and_near": round(p_sn, 4), "product": round(p_s * p_n, 4)}
from scipy.stats import chi2_contingency  # noqa: E402
chi = chi2_contingency(pd.crosstab(df.verdict == "SCRAP", near))
R["independence_scrap_edge"]["chi2"] = round(float(chi[0]), 2)
R["independence_scrap_edge"]["p_value"] = float(chi[1])

# ---- 3. continuous variables: mean, variance, quantiles per type
q = df.groupby("defect_type").length_mm.describe(percentiles=[0.05, 0.5, 0.95]).reindex(TYPES)
R["length_by_type"] = q[["mean", "std", "5%", "50%", "95%"]].round(3).to_dict(orient="index")

# ---- 4. covariance / correlation
corr = df[FEATURES].corr()
R["top_correlations"] = sorted(([a, b, round(corr.loc[a, b], 3)] for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]),
                               key=lambda t: -abs(t[2]))[:8]

# ---- 5. polynomial curve fitting (Bishop ch.1): scratch area as a function of length
sc_tr = train[train.defect_type == "scratch"].sample(12, random_state=3)
sc_va = val[val.defect_type == "scratch"]
x0, x1 = sc_tr.length_mm.min(), sc_tr.length_mm.max()
norm = lambda x: (x - x0) / (x1 - x0)  # noqa: E731
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))  # noqa: E731
fits = {}
for M in range(0, 10):
    Phi = np.vander(norm(sc_tr.length_mm.values), M + 1, increasing=True)
    w = np.linalg.lstsq(Phi, sc_tr.area_mm2.values, rcond=None)[0]
    Pv = np.vander(norm(sc_va.length_mm.values), M + 1, increasing=True)
    fits[M] = {"train_rmse": rmse(Phi @ w, sc_tr.area_mm2.values), "val_rmse": rmse(Pv @ w, sc_va.area_mm2.values), "w": w}
lam = np.exp(-6)
Phi9 = np.vander(norm(sc_tr.length_mm.values), 10, increasing=True)
w_reg = np.linalg.solve(Phi9.T @ Phi9 + lam * np.eye(10), Phi9.T @ sc_tr.area_mm2.values)
fits["9_regularised"] = {"train_rmse": rmse(Phi9 @ w_reg, sc_tr.area_mm2.values),
                         "val_rmse": rmse(np.vander(norm(sc_va.length_mm.values), 10, increasing=True) @ w_reg, sc_va.area_mm2.values)}
R["curve_fitting"] = {str(k): {kk: round(vv, 5) for kk, vv in v.items() if kk != "w"} for k, v in fits.items()}
R["curve_fitting_n_train"], R["curve_fitting_n_val"] = len(sc_tr), len(sc_va)

# ---------------- figures
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
pt.plot.bar(ax=ax[0], color="#1d4ed8"); ax[0].set_title("Prior P(defect type)"); ax[0].set_ylabel("probability"); ax[0].tick_params(axis="x", rotation=25)
cond.plot.bar(ax=ax[1], stacked=True, color=["#059669", "#d97706", "#dc2626"]); ax[1].set_title("P(verdict | defect type)")
ax[1].tick_params(axis="x", rotation=25); ax[1].legend(fontsize=7, loc="lower right")
save_fig(fig, "u1_probabilities")

fig, ax = plt.subplots(1, 3, figsize=(10, 3))
for t in TYPES:
    d = df[df.defect_type == t]
    ax[0].hist(np.log10(d.area_mm2), bins=30, alpha=0.55, label=t, density=True)
    ax[1].hist(d.contrast, bins=30, alpha=0.55, label=t, density=True)
    ax[2].hist(d.aspect_ratio.clip(upper=20), bins=30, alpha=0.55, label=t, density=True)
ax[0].set_xlabel("log10 area (mm²)"); ax[1].set_xlabel("contrast (grey levels)"); ax[2].set_xlabel("aspect ratio (clipped at 20)")
for a in ax: a.set_ylabel("density")
ax[0].legend(fontsize=7)
save_fig(fig, "u1_distributions")

fig, ax = plt.subplots(figsize=(6.4, 5.2))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATURES))); ax.set_xticklabels(FEATURES, rotation=90, fontsize=7)
ax.set_yticks(range(len(FEATURES))); ax.set_yticklabels(FEATURES, fontsize=7); ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Pearson correlation of the 18 features")
save_fig(fig, "u1_correlation")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
xs = np.linspace(0, 1, 200)
ax[0].scatter(norm(sc_va.length_mm), sc_va.area_mm2, s=8, color="#94a3b8", label="validation scratches")
ax[0].scatter(norm(sc_tr.length_mm), sc_tr.area_mm2, s=22, color="#111827", label="12 training points", zorder=3)
for M, c in ((1, "#1d4ed8"), (3, "#059669"), (9, "#dc2626")):
    ax[0].plot(xs, np.vander(xs, M + 1, increasing=True) @ fits[M]["w"], color=c, label=f"M = {M}")
ax[0].set_ylim(-0.05, sc_va.area_mm2.quantile(0.98) * 1.3); ax[0].set_xlabel("normalised length"); ax[0].set_ylabel("area (mm²)")
ax[0].legend(fontsize=7); ax[0].set_title("Polynomial fits")
Ms = list(range(10))
ax[1].plot(Ms, [fits[m]["train_rmse"] for m in Ms], "o-", label="training")
ax[1].plot(Ms, [fits[m]["val_rmse"] for m in Ms], "s-", label="validation")
ax[1].set_yscale("log"); ax[1].set_xlabel("polynomial order M"); ax[1].set_ylabel("RMSE (mm²)"); ax[1].legend(); ax[1].set_title("Over-fitting with model order")
save_fig(fig, "u1_curve_fitting")

save_results("unit1", R)
print({k: R[k] for k in ("shape", "missing_values", "P_type", "P_verdict")})
print("bayes", R["bayes_bright"]); print("indep", R["independence_scrap_edge"])
print("curve", R["curve_fitting"]); print(R["top_correlations"][:4])
