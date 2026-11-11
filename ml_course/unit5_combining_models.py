"""Unit 5 - Combining models: CART, boosting, adaptive basis functions, GAM, ensembles and
Bayesian model averaging, on the SAME task, features and test split as the Unit 2 verdict models:
learn the PASS / REWORK / SCRAP inspection decision directly from the 18 defect features.

CART (Gini) and AdaBoost (SAMME) are implemented from scratch; gradient boosting, random forest
and the spline GAM use scikit-learn; Bayesian model averaging is implemented here.
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common import FEATURES, RES, SEED, VERDICTS, Standardiser, cls_metrics, load, plt, save_fig, save_results, splits

df = load()
train, val, test = splits(df)
LOGF = ("area_mm2", "length_mm", "width_mm", "aspect_ratio", "perimeter_mm")
def X(d):
    X = d[FEATURES].values.astype(float).copy()
    for f in LOGF: j = FEATURES.index(f); X[:, j] = np.log(X[:, j])
    return X
sc = Standardiser().fit(X(train))
Ztr, Zva, Zte = sc.transform(X(train)), sc.transform(X(val)), sc.transform(X(test))
ytr = np.array([VERDICTS.index(v) for v in train.verdict]); yva = np.array([VERDICTS.index(v) for v in val.verdict])
yte = np.array([VERDICTS.index(v) for v in test.verdict]); K = 3
Zfit, yfit = np.vstack([Ztr, Zva]), np.r_[ytr, yva]     # final fit on train+val after selection
cvk = StratifiedKFold(5, shuffle=True, random_state=SEED)
R, probs, timing = {"n_fit": len(yfit), "n_test": len(yte)}, {}, {}


# =============================================================== CART from scratch
class CART:
    """Classification tree grown greedily on the Gini impurity, with sample weights (for boosting)."""
    def __init__(self, max_depth=6, min_leaf=3):
        self.max_depth, self.min_leaf = max_depth, min_leaf

    def fit(self, Xa, y, w=None):
        self.w_all = np.ones(len(y)) if w is None else w
        self.root = self._grow(Xa, y, self.w_all, 0)
        return self

    def _leaf(self, y, w):
        p = np.bincount(y, weights=w, minlength=K); return {"p": p / max(p.sum(), 1e-12)}

    def _grow(self, Xa, y, w, depth):
        node = self._leaf(y, w)
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or np.max(node["p"]) > 0.999:
            return node
        best = (0.0, None, None)
        W = w.sum(); parent = 1 - np.sum(node["p"] ** 2)
        for j in range(Xa.shape[1]):
            o = np.argsort(Xa[:, j]); xs, ys, ws = Xa[o, j], y[o], w[o]
            cw = np.cumsum(np.eye(K)[ys] * ws[:, None], 0)          # cumulative class weights
            left, tot = cw[:-1], cw[-1]; right = tot - left
            wl, wr = left.sum(1), right.sum(1)
            valid = (xs[1:] > xs[:-1]) & (np.arange(1, len(xs)) >= self.min_leaf) & (np.arange(1, len(xs)) <= len(xs) - self.min_leaf)
            if not valid.any(): continue
            gl = 1 - np.sum((left / np.maximum(wl, 1e-12)[:, None]) ** 2, 1)
            gr = 1 - np.sum((right / np.maximum(wr, 1e-12)[:, None]) ** 2, 1)
            gain = parent - (wl * gl + wr * gr) / W
            gain[~valid] = -1; i = int(np.argmax(gain))
            if gain[i] > best[0]: best = (gain[i], j, (xs[i] + xs[i + 1]) / 2)
        if best[1] is None: return node
        j, thr = best[1], best[2]; m = Xa[:, j] <= thr
        node.update(feature=j, threshold=thr, gain=best[0],
                    left=self._grow(Xa[m], y[m], w[m], depth + 1), right=self._grow(Xa[~m], y[~m], w[~m], depth + 1))
        return node

    def predict_proba(self, Xa):
        out = np.empty((len(Xa), K))
        for i, x in enumerate(Xa):
            n = self.root
            while "feature" in n: n = n["left"] if x[n["feature"]] <= n["threshold"] else n["right"]
            out[i] = n["p"]
        return out

    def importances(self):
        imp = np.zeros(len(FEATURES))
        def walk(n):
            if "feature" in n: imp[n["feature"]] += n["gain"]; walk(n["left"]); walk(n["right"])
        walk(self.root); return imp / imp.sum()

    def n_leaves(self):
        def c(n): return 1 if "feature" not in n else c(n["left"]) + c(n["right"])
        return c(self.root)


best = None
for d in (2, 3, 4, 5, 6, 8, 10):
    for ml in (1, 3, 5):
        acc = np.mean(CART(d, ml).fit(Ztr, ytr).predict_proba(Zva).argmax(1) == yva)
        if best is None or acc > best[0]: best = (acc, d, ml)
t0 = time.perf_counter(); cart = CART(best[1], best[2]).fit(Zfit, yfit); timing["CART (from scratch)"] = time.perf_counter() - t0
probs["CART (from scratch)"] = cart.predict_proba(Zte)
R["cart"] = {"max_depth": best[1], "min_leaf": best[2], "val_accuracy": best[0], "leaves": cart.n_leaves(),
             "importances": dict(zip(FEATURES, cart.importances().round(4).tolist()))}
lib = DecisionTreeClassifier(max_depth=best[1], min_samples_leaf=best[2], random_state=SEED).fit(Zfit, yfit)
R["cart"]["sklearn_test_accuracy"] = float(lib.score(Zte, yte))


# =============================================================== AdaBoost (SAMME) from scratch
def adaboost(Xa, y, M, depth, lr=1.0):
    w = np.ones(len(y)) / len(y); learners = []
    for m in range(M):
        h = CART(depth, 1).fit(Xa, y, w * len(y)); pred = h.predict_proba(Xa).argmax(1)
        err = np.sum(w * (pred != y)) / w.sum()
        if err >= 1 - 1 / K: break
        alpha = lr * (np.log((1 - err) / max(err, 1e-10)) + np.log(K - 1))
        w *= np.exp(alpha * (pred != y)); w /= w.sum(); learners.append((alpha, h))
    return learners
def ada_scores(learners, Xa, upto=None):
    s = np.zeros((len(Xa), K))
    for a, h in learners[:upto]: s[np.arange(len(Xa)), h.predict_proba(Xa).argmax(1)] += a
    return s
best = None
for depth in (1, 2, 3):
    L = adaboost(Ztr, ytr, 150, depth, 0.5)
    for M in (25, 50, 100, 150):
        acc = np.mean(ada_scores(L, Zva, M).argmax(1) == yva)
        if best is None or acc > best[0]: best = (acc, depth, M)
t0 = time.perf_counter(); ada = adaboost(Zfit, yfit, best[2], best[1], 0.5); timing["AdaBoost-SAMME (from scratch)"] = time.perf_counter() - t0
s = ada_scores(ada, Zte); e = np.exp(s / max(np.abs(s).max(), 1e-9) * 5); probs["AdaBoost-SAMME (from scratch)"] = e / e.sum(1, keepdims=True)
R["adaboost"] = {"tree_depth": best[1], "rounds": len(ada), "val_accuracy": best[0], "learning_rate": 0.5}
stage_acc = [float(np.mean(ada_scores(ada, Zte, m).argmax(1) == yte)) for m in range(1, len(ada) + 1)]


# =============================================================== library models with 5-fold CV
def cv_fit(name, est, grid):
    g = GridSearchCV(est, grid, cv=cvk, scoring="accuracy", n_jobs=-1).fit(Zfit, yfit)
    t0 = time.perf_counter(); m = g.best_estimator_.fit(Zfit, yfit); timing[name] = time.perf_counter() - t0
    probs[name] = m.predict_proba(Zte)
    R.setdefault("cv", {})[name] = {"best_params": g.best_params_, "cv_accuracy": float(g.best_score_)}
    return m
gb = cv_fit("Gradient boosting", GradientBoostingClassifier(random_state=SEED),
            {"n_estimators": [100, 300], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]})
rf = cv_fit("Random forest", RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"n_estimators": [300], "max_features": ["sqrt", 0.5], "min_samples_leaf": [1, 3]})
gam = cv_fit("GAM (cubic splines + logistic)", make_pipeline(SplineTransformer(degree=3), LogisticRegression(max_iter=5000)),
             {"splinetransformer__n_knots": [5, 8], "logisticregression__C": [0.3, 1, 3]})
svm = cv_fit("RBF-kernel SVM (Unit 2)", SVC(probability=True, random_state=SEED), {"C": [10, 100], "gamma": [0.05, 0.2]})
lr = cv_fit("Logistic regression (Unit 2)", LogisticRegression(max_iter=5000), {"C": [0.1, 1, 10]})


# =============================================================== Bayesian model averaging + voting
# p(M_k | D) proportional to p(D | M_k) p(M_k); the evidence is approximated by the 5-fold cross-validated
# predictive likelihood on the fitting data (uniform prior). Prediction = sum_k p(M_k | D) p(y | x, M_k).
cands = ["Gradient boosting", "Random forest", "GAM (cubic splines + logistic)", "RBF-kernel SVM (Unit 2)", "Logistic regression (Unit 2)"]
from sklearn.base import clone  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402
est = {"Gradient boosting": gb, "Random forest": rf, "GAM (cubic splines + logistic)": gam, "RBF-kernel SVM (Unit 2)": svm, "Logistic regression (Unit 2)": lr}
logev = {}
for n in cands:
    p = cross_val_predict(clone(est[n]), Zfit, yfit, cv=cvk, method="predict_proba")
    logev[n] = float(np.log(np.clip(p[np.arange(len(yfit)), yfit], 1e-12, 1)).sum())
mx = max(logev.values()); post = {n: np.exp(v - mx) for n, v in logev.items()}; Zs = sum(post.values())
post = {n: v / Zs for n, v in post.items()}
probs["Bayesian model averaging"] = sum(post[n] * probs[n] for n in cands)
probs["Soft-voting ensemble (GB + RF + SVM)"] = (probs["Gradient boosting"] + probs["Random forest"] + probs["RBF-kernel SVM (Unit 2)"]) / 3
R["bma"] = {"log_evidence_cv": logev, "posterior_weights": post}

# =============================================================== evaluation
R["results"] = {}
for n, p in probs.items():
    pred = p.argmax(1)
    m = cls_metrics([VERDICTS[i] for i in yte], [VERDICTS[i] for i in pred], VERDICTS)
    m["log_loss"] = float(-np.mean(np.log(np.clip(p[np.arange(len(yte)), yte], 1e-12, 1))))
    m["train_seconds"] = timing.get(n)
    R["results"][n] = m
    print(f"{n:38s} acc {m['accuracy']:.3f}  F1 {m['macro_f1']:.3f}  logloss {m['log_loss']:.3f}")
u2 = json.loads((RES / "unit2.json").read_text())["classification"]["verdict"]
R["unit2_reference"] = {n: {"accuracy": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"]} for n, r in u2.items()}
# McNemar test: best Unit 5 model vs best Unit 2 model on the same 301 test defects
best5 = max((n for n in probs if "Unit 2" not in n), key=lambda n: R["results"][n]["accuracy"])
a = probs[best5].argmax(1) == yte; b = probs["RBF-kernel SVM (Unit 2)"].argmax(1) == yte
n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
from scipy.stats import binomtest  # noqa: E402
R["mcnemar"] = {"model_a": best5, "model_b": "RBF-kernel SVM (Unit 2)", "a_right_b_wrong": n10, "a_wrong_b_right": n01,
                "p_value_exact": float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0}
R["importances_rf"] = dict(sorted(zip(FEATURES, rf.feature_importances_.round(4).tolist()), key=lambda t: -t[1]))
R["importances_gb"] = dict(sorted(zip(FEATURES, gb.feature_importances_.round(4).tolist()), key=lambda t: -t[1]))
print("best", best5, R["mcnemar"], "\nBMA", {k: round(v, 4) for k, v in post.items()}, "\ncart", R["cart"]["max_depth"], R["cart"]["leaves"], "sk", R["cart"]["sklearn_test_accuracy"], "ada", R["adaboost"])

# ---------------- figures
names = list(R["results"]) ; accs = [R["results"][n]["accuracy"] for n in names]
u2n = list(R["unit2_reference"]); u2a = [R["unit2_reference"][n]["accuracy"] for n in u2n]
allN = [f"U2: {n}" for n in u2n] + [f"U5: {n}" for n in names if "Unit 2" not in n]
allA = u2a + [R["results"][n]["accuracy"] for n in names if "Unit 2" not in n]
o = np.argsort(allA)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(np.array(allN)[o], np.array(allA)[o], color=["#94a3b8" if allN[i].startswith("U2") else "#1d4ed8" for i in o])
for y_, v in enumerate(np.array(allA)[o]): ax.text(v + 0.002, y_, f"{v:.3f}", va="center", fontsize=7)
ax.set_xlim(0.8, 1.0); ax.set_xlabel("test accuracy (301 defects)"); ax.set_title("PASS / REWORK / SCRAP learned from features: Unit 2 (grey) vs Unit 5 (blue)")
save_fig(fig, "u5_comparison")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
imp = R["importances_rf"]; top = list(imp)[:10]
ax[0].barh(top[::-1], [imp[t] for t in top[::-1]], color="#1d4ed8"); ax[0].set_title("Random forest feature importance (top 10)")
ax[1].plot(range(1, len(stage_acc) + 1), stage_acc, color="#d97706"); ax[1].set_xlabel("boosting rounds"); ax[1].set_ylabel("test accuracy")
ax[1].set_title("AdaBoost: accuracy vs number of weak learners")
save_fig(fig, "u5_importance_boosting")

fig, ax = plt.subplots(figsize=(11, 4.5))
show = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(Zfit, yfit)
plot_tree(show, feature_names=FEATURES, class_names=VERDICTS, filled=True, fontsize=6, ax=ax, impurity=False, proportion=True)
ax.set_title("Top three levels of a CART tree (standardised features)")
save_fig(fig, "u5_cart_tree")
save_results("unit5", R)
