"""Unit 2 - Linear models for regression and classification (implemented from scratch in NumPy).

Regression : estimate a defect's physical AREA (log mm^2) from shape/appearance features
             without the pixel count  ->  least squares, ridge, Bayesian linear regression
Classification: defect TYPE (5 classes) from all 18 features
             ->  Gaussian generative classifier (shared covariance), Bayesian logistic regression
                 (Laplace approximation), linear SVM (sub-gradient), RBF-kernel SVM (kernel trick)
Each predicted type is combined with the measured size through the quality rules to give the
PASS / REWORK / SCRAP verdict (the project's real decision).
"""
from __future__ import annotations

import time

import numpy as np
import yaml

from common import FEATURES, TYPES, VERDICTS, SEED, Standardiser, cls_metrics, load, plt, save_fig, save_results, splits

rng = np.random.default_rng(SEED)
df = load()
train, val, test = splits(df)
R = {"n_train": len(train), "n_val": len(val), "n_test": len(test)}

# =============================================================== REGRESSION
REG_X = ["length_mm", "width_mm", "aspect_ratio", "n_parts", "mean_gray", "std_gray", "contrast",
         "mean_saturation", "mean_hue", "edge_strength", "edge_distance", "centre_distance", "body_mm"]
def reg_xy(d):
    X = d[REG_X].values.astype(float)
    X = np.column_stack([X, np.log(d.length_mm.values), np.log(d.width_mm.values)])   # log features (area ~ L x W)
    return X, np.log(d.area_mm2.values)
Xtr, ytr = reg_xy(train); Xva, yva = reg_xy(val); Xte, yte = reg_xy(test)
sc = Standardiser().fit(Xtr)
add1 = lambda X: np.column_stack([np.ones(len(X)), X])  # noqa: E731
Ptr, Pva, Pte = add1(sc.transform(Xtr)), add1(sc.transform(Xva)), add1(sc.transform(Xte))


def reg_report(pred_log, y_log):
    a, b = np.exp(pred_log), np.exp(y_log)
    res = y_log - pred_log
    return {"rmse_log": float(np.sqrt(np.mean(res ** 2))), "r2_log": float(1 - res.var() / y_log.var()),
            "mae_mm2": float(np.mean(np.abs(a - b))), "mape_pct": float(100 * np.mean(np.abs(a - b) / b))}


# (a) maximum likelihood = ordinary least squares, normal equations w = (Phi^T Phi)^-1 Phi^T t
w_ols = np.linalg.solve(Ptr.T @ Ptr, Ptr.T @ ytr)
beta_ml = 1 / np.mean((ytr - Ptr @ w_ols) ** 2)
# (b) ridge: w = (lambda I + Phi^T Phi)^-1 Phi^T t, lambda by 5-fold CV on the training split
def ridge(P, y, lam):
    I = np.eye(P.shape[1]); I[0, 0] = 0          # do not penalise the bias
    return np.linalg.solve(P.T @ P + lam * I, P.T @ y)
folds = np.array_split(rng.permutation(len(Ptr)), 5)
lams = 10.0 ** np.arange(-4, 3.01, 0.5)
cv = []
for lam in lams:
    e = []
    for k in range(5):
        tr_i = np.concatenate([folds[j] for j in range(5) if j != k])
        w = ridge(Ptr[tr_i], ytr[tr_i], lam)
        e.append(np.mean((Ptr[folds[k]] @ w - ytr[folds[k]]) ** 2))
    cv.append(float(np.sqrt(np.mean(e))))
lam_best = float(lams[int(np.argmin(cv))])
w_ridge = ridge(Ptr, ytr, lam_best)
# (c) Bayesian linear regression: prior N(0, a^-1 I), noise precision b; a, b by evidence maximisation (Bishop 3.5)
alpha, beta = 1.0, 1.0
eig = np.linalg.eigvalsh(Ptr.T @ Ptr)
for it in range(200):
    S_N = np.linalg.inv(alpha * np.eye(Ptr.shape[1]) + beta * Ptr.T @ Ptr)
    m_N = beta * S_N @ Ptr.T @ ytr
    lam_i = beta * eig
    gamma = float(np.sum(lam_i / (alpha + lam_i)))
    a_new = gamma / float(m_N @ m_N)
    b_new = (len(ytr) - gamma) / float(np.sum((ytr - Ptr @ m_N) ** 2))
    if abs(a_new - alpha) < 1e-8 and abs(b_new - beta) < 1e-8:
        break
    alpha, beta = a_new, b_new
pred_var = 1 / beta + np.sum(Pte @ S_N * Pte, axis=1)
inside = np.mean(np.abs(yte - Pte @ m_N) <= 1.96 * np.sqrt(pred_var))
R["regression"] = {
    "target": "log area (mm^2)", "features": REG_X + ["log length", "log width"],
    "ols": {"test": reg_report(Pte @ w_ols, yte), "val": reg_report(Pva @ w_ols, yva), "noise_sd_ml": float(beta_ml ** -0.5)},
    "ridge": {"lambda_cv": lam_best, "cv_rmse": dict(zip([f"{l:.4g}" for l in lams], cv)), "test": reg_report(Pte @ w_ridge, yte), "val": reg_report(Pva @ w_ridge, yva)},
    "bayesian": {"alpha": alpha, "beta": beta, "effective_params_gamma": gamma, "iterations": it + 1,
                 "test": reg_report(Pte @ m_N, yte), "val": reg_report(Pva @ m_N, yva), "pi95_coverage_test": float(inside),
                 "mean_pred_sd": float(np.mean(np.sqrt(pred_var)))},
    "coefficients_ols": dict(zip(["bias"] + REG_X + ["log length", "log width"], w_ols.round(4).tolist())),
}
from sklearn.linear_model import LinearRegression  # noqa: E402  (sanity check against a library)
R["regression"]["sklearn_check_max_abs_diff"] = float(np.max(np.abs(LinearRegression().fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte)) - Pte @ w_ols)))

# =============================================================== CLASSIFICATION
Xtr_c, Xva_c, Xte_c = (d[FEATURES].values.astype(float) for d in (train, val, test))
for X in (Xtr_c, Xva_c, Xte_c):          # heavy-tailed size features -> log scale
    for f in ("area_mm2", "length_mm", "width_mm", "aspect_ratio", "perimeter_mm"):
        j = FEATURES.index(f); X[:, j] = np.log(X[:, j])
scc = Standardiser().fit(Xtr_c)
Ztr, Zva, Zte = scc.transform(Xtr_c), scc.transform(Xva_c), scc.transform(Xte_c)
TASKS = {"type": (TYPES, "defect_type"), "verdict": (VERDICTS, "verdict")}


def sigmoid(a): return 1 / (1 + np.exp(-np.clip(a, -30, 30)))
def blr_fit(P, t, alpha):
    """Bayesian logistic regression: MAP weights by Newton-Raphson (IRLS), Gaussian prior N(0, 1/alpha),
    then the Laplace approximation S_N = (Phi^T R Phi + alpha I)^-1 of the posterior covariance."""
    w = np.zeros(P.shape[1])
    for _ in range(50):
        y = sigmoid(P @ w)
        g = P.T @ (y - t) + alpha * w
        H = P.T @ (P * (y * (1 - y))[:, None]) + alpha * np.eye(len(w))
        step = np.linalg.solve(H, g); w -= step
        if np.max(np.abs(step)) < 1e-7: break
    y = sigmoid(P @ w)
    return w, np.linalg.inv(P.T @ (P * (y * (1 - y))[:, None]) + alpha * np.eye(len(w)))
def blr_predict(P, w, S_N):
    """Predictive probability with the probit approximation: sigma(kappa(s^2) mu_a), kappa = (1 + pi s^2/8)^-1/2."""
    mu_a = P @ w; s2 = np.sum(P @ S_N * P, 1)
    return sigmoid(mu_a / np.sqrt(1 + np.pi * s2 / 8))
def svm_fit(Z, t, lam=1e-3, epochs=60, seed=SEED):
    """Linear soft-margin SVM: minimise lam/2 ||w||^2 + mean hinge loss by mini-batch sub-gradient (Pegasos)."""
    r = np.random.default_rng(seed); w = np.zeros(Z.shape[1]); b = 0.0; step = 0
    for ep in range(epochs):
        for idx in np.array_split(r.permutation(len(Z)), len(Z) // 32):
            step += 1; eta = 1 / (lam * step)
            m = t[idx] * (Z[idx] @ w + b) < 1
            w = (1 - eta * lam) * w + eta * (t[idx][m, None] * Z[idx][m]).sum(0) / len(idx)
            b += eta * t[idx][m].sum() / len(idx) * 0.1
    return w, b


from sklearn.svm import SVC  # noqa: E402
from qc.quality import Measurement, judge_defect  # noqa: E402
RULES = yaml.safe_load(open("../configs/quality_rules.yaml"))
def verdicts(types, d):
    return [judge_defect(t, Measurement(a, l, w), RULES)[0] for t, a, l, w in zip(types, d.area_mm2, d.length_mm, d.width_mm)]

P1tr, P1va, P1te = add1(Ztr), add1(Zva), add1(Zte)
R["classification"], R["hyperparameters"], PRED = {}, {}, {}
for task, (labels, col) in TASKS.items():
    ytr_c = np.array([labels.index(t) for t in train[col]]); yva_c = np.array([labels.index(t) for t in val[col]])
    K = len(labels); models, timing, hp = {}, {}, {}
    # (1) probabilistic generative model: Gaussian class-conditionals with shared covariance (LDA)
    t0 = time.perf_counter()
    mus = np.array([Ztr[ytr_c == k].mean(0) for k in range(K)])
    Sig = sum(np.cov(Ztr[ytr_c == k].T, bias=True) * np.sum(ytr_c == k) for k in range(K)) / len(Ztr) + 1e-6 * np.eye(Ztr.shape[1])
    Si = np.linalg.inv(Sig); priors = np.bincount(ytr_c, minlength=K) / len(ytr_c)
    W_g = (Si @ mus.T).T; b_g = -0.5 * np.sum(mus @ Si * mus, 1) + np.log(priors)
    models["Gaussian generative (LDA)"] = (lambda W, b: (lambda Z: Z @ W.T + b))(W_g, b_g)
    timing["Gaussian generative (LDA)"] = time.perf_counter() - t0
    # (2) Bayesian logistic regression, one-vs-rest, alpha chosen on validation
    best = None
    for a in (0.01, 0.1, 1, 10):
        ws = [blr_fit(P1tr, (ytr_c == k).astype(float), a) for k in range(K)]
        acc = np.mean(np.argmax(np.column_stack([blr_predict(P1va, *w) for w in ws]), 1) == yva_c)
        if best is None or acc > best[0]: best = (acc, a)
    t0 = time.perf_counter()
    ws = [blr_fit(P1tr, (ytr_c == k).astype(float), best[1]) for k in range(K)]
    timing["Bayesian logistic regression"] = time.perf_counter() - t0; hp["blr_alpha"] = best[1]
    models["Bayesian logistic regression"] = (lambda ws: (lambda Z: np.column_stack([blr_predict(add1(Z), *w) for w in ws])))(ws)
    # (3) linear SVM from scratch, lambda on validation
    best = None
    for lam in (1e-4, 1e-3, 1e-2):
        sw = [svm_fit(Ztr, np.where(ytr_c == k, 1.0, -1.0), lam) for k in range(K)]
        acc = np.mean(np.argmax(np.column_stack([Zva @ w + b for w, b in sw]), 1) == yva_c)
        if best is None or acc > best[0]: best = (acc, lam)
    t0 = time.perf_counter()
    sw = [svm_fit(Ztr, np.where(ytr_c == k, 1.0, -1.0), best[1]) for k in range(K)]
    timing["Linear SVM (from scratch)"] = time.perf_counter() - t0; hp["svm_lambda"] = best[1]
    models["Linear SVM (from scratch)"] = (lambda sw: (lambda Z: np.column_stack([Z @ w + b for w, b in sw])))(sw)
    # (4) RBF-kernel SVM (kernel trick), C and gamma on validation
    best = None
    for C_ in (1, 10, 100):
        for g in (0.01, 0.05, 0.2):
            acc = SVC(C=C_, gamma=g).fit(Ztr, ytr_c).score(Zva, yva_c)
            if best is None or acc > best[0]: best = (acc, C_, g)
    t0 = time.perf_counter()
    rbf = SVC(C=best[1], gamma=best[2]).fit(Ztr, ytr_c)
    timing["RBF-kernel SVM"] = time.perf_counter() - t0
    hp.update(rbf_C=best[1], rbf_gamma=best[2], n_support_vectors=int(rbf.n_support_.sum()))
    models["RBF-kernel SVM"] = (lambda m: (lambda Z: m.decision_function(Z)))(rbf)
    R["hyperparameters"][task] = hp
    R["classification"][task] = {}
    PRED[task] = {}
    for name, f in models.items():
        pnames = [labels[i] for i in np.argmax(f(Zte), 1)]; PRED[task][name] = pnames
        r = {"test": cls_metrics(list(test[col]), pnames, labels),
             "val_accuracy": float(np.mean(np.argmax(f(Zva), 1) == yva_c)), "train_seconds": timing[name]}
        if task == "type":       # type + measured size -> rules -> verdict
            r["verdict_via_rules"] = cls_metrics(list(test.verdict), verdicts(pnames, test), VERDICTS)
        R["classification"][task][name] = r
        print(f"{task:8s} {name:32s} acc {r['test']['accuracy']:.3f}  F1 {r['test']['macro_f1']:.3f}")
print("regression", {k: R["regression"][k]["test"] for k in ("ols", "ridge", "bayesian")}, "lambda", lam_best, "alpha", alpha, "beta", beta)
np.save("results/u2_verdict_test_pred.npy", np.array([PRED["verdict"][n] for n in PRED["verdict"]]))

# ---------------- figures
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
ax[0].semilogx(lams, cv, "o-"); ax[0].axvline(lam_best, ls="--", color="#dc2626"); ax[0].set_xlabel("λ"); ax[0].set_ylabel("5-fold CV RMSE (log mm²)"); ax[0].set_title("Ridge: choosing λ")
o = np.argsort(Pte @ m_N)
ax[1].scatter(Pte @ m_N, yte, s=6, alpha=0.6); lim = [yte.min(), yte.max()]
ax[1].plot(lim, lim, color="#111827", lw=1); ax[1].set_xlabel("predicted log area"); ax[1].set_ylabel("true log area"); ax[1].set_title("Bayesian LR: test predictions")
sd = np.sqrt(pred_var)
ax[2].plot(np.arange(len(o)), (Pte @ m_N)[o], color="#1d4ed8", lw=1, label="predictive mean")
ax[2].fill_between(np.arange(len(o)), (Pte @ m_N - 1.96 * sd)[o], (Pte @ m_N + 1.96 * sd)[o], alpha=0.25, label="95 % interval")
ax[2].scatter(np.arange(len(o)), yte[o], s=3, color="#111827", label="true"); ax[2].set_xlabel("test defects (sorted)"); ax[2].legend(fontsize=7)
ax[2].set_title(f"Predictive uncertainty ({100*inside:.0f} % inside)")
save_fig(fig, "u2_regression")

fig, axs = plt.subplots(1, 4, figsize=(12, 3))
for ax, name in zip(axs, R["classification"]["verdict"]):
    cm = np.array(R["classification"]["verdict"][name]["test"]["confusion"])
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for i in range(3):
        for j in range(3): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(VERDICTS, fontsize=7); ax.set_yticklabels(VERDICTS, fontsize=7)
    ax.set_title(f"{name}\nacc {R['classification']['verdict'][name]['test']['accuracy']:.3f}", fontsize=8)
axs[0].set_ylabel("true verdict"); [a.set_xlabel("predicted") for a in axs]
save_fig(fig, "u2_confusion")

save_results("unit2", R)
