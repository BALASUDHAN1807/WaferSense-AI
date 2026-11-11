"""Unit 4 - Hidden Markov models on a production-line sequence (implemented from scratch in NumPy).

Sequential dataset: "WaferSense Line Log".  Devices pass the camera one every 2 s.  The line has
a hidden condition z_t in {NORMAL, DEGRADED, FAULT} (e.g. flux residue building up, a handler
damaging leads) that changes as a Markov chain.  The condition sets how likely each true outcome
is; the OBSERVATION x_t is the decision that the trained WaferSense vision system actually
predicted for a real held-out test device with that true outcome (so the observations contain the
vision model's real errors).  Goal: recover the hidden line condition from the decisions alone.

Algorithms: first-order Markov chain (baseline), HMM learned by Baum-Welch (EM with scaled
forward-backward), Viterbi decoding, forward filtering for an online fault alarm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from common import HERE, SEED, plt, save_fig, save_results

STATES = ["NORMAL", "DEGRADED", "FAULT"]
OBS = ["PASS", "REWORK", "SCRAP", "MISSED"]
A_TRUE = np.array([[0.994, 0.005, 0.001],
                   [0.015, 0.980, 0.005],
                   [0.030, 0.000, 0.970]])
PI_TRUE = np.array([0.90, 0.07, 0.03])
OUTCOME = np.array([[0.80, 0.12, 0.08],      # P(true decision | condition): PASS, REWORK, SCRAP
                    [0.40, 0.45, 0.15],
                    [0.20, 0.10, 0.70]])
N_SHIFTS, LEN, DT = 24, 600, 2.0              # 24 shifts x 600 devices, one device every 2 s (20 min)

rng = np.random.default_rng(SEED)
pool = pd.read_csv(HERE / "data" / "wafersense_test_device_predictions.csv")
by_true = {d: pool[pool.true_decision == d].reset_index(drop=True) for d in ("PASS", "REWORK", "SCRAP")}

# ---------------- build the sequential dataset
rows = []
for s in range(N_SHIFTS):
    z = rng.choice(3, p=PI_TRUE)
    for t in range(LEN):
        if t > 0: z = rng.choice(3, p=A_TRUE[z])
        true_dec = ["PASS", "REWORK", "SCRAP"][rng.choice(3, p=OUTCOME[z])]
        dev = by_true[true_dec].iloc[rng.integers(len(by_true[true_dec]))]
        rows.append({"shift": s, "t_seconds": t * DT, "device_ref": dev.device, "true_decision": true_dec,
                     "observed_decision": dev.predicted_decision, "hidden_state": STATES[z]})
log = pd.DataFrame(rows)
log.to_csv(HERE / "data" / "wafersense_line_log.csv", index=False)
seqs = [np.array([OBS.index(o) for o in g.observed_decision]) for _, g in log.groupby("shift")]
zs = [np.array([STATES.index(o) for o in g.hidden_state]) for _, g in log.groupby("shift")]
tr_idx, va_idx, te_idx = list(range(16)), list(range(16, 20)), list(range(20, 24))
R = {"dataset": {"shifts": N_SHIFTS, "devices_per_shift": LEN, "interval_s": DT, "total": len(log),
                 "state_share": log.hidden_state.value_counts(normalize=True).round(4).to_dict(),
                 "observed_share": log.observed_decision.value_counts(normalize=True).round(4).to_dict(),
                 "missing_timestamps": 0, "splits": {"train": tr_idx, "val": va_idx, "test": te_idx}}}
# empirical emission matrix B_true = P(observed | state) implied by OUTCOME and the vision model's confusion
conf = pd.crosstab(pool.true_decision, pool.predicted_decision, normalize="index").reindex(index=["PASS", "REWORK", "SCRAP"], columns=OBS).fillna(0).values
B_TRUE = OUTCOME @ conf


# ---------------- HMM algorithms
def forward_backward(x, pi, A, B):
    """Scaled forward-backward (Bishop 13.2.4). Returns gamma, xi_sum, log-likelihood, alpha_hat."""
    T, K = len(x), len(pi)
    a = np.zeros((T, K)); c = np.zeros(T)
    a[0] = pi * B[:, x[0]]; c[0] = a[0].sum(); a[0] /= c[0]
    for t in range(1, T):
        a[t] = (a[t - 1] @ A) * B[:, x[t]]; c[t] = a[t].sum(); a[t] /= c[t]
    b = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        b[t] = (A @ (B[:, x[t + 1]] * b[t + 1])) / c[t + 1]
    gamma = a * b
    xi = np.zeros((K, K))
    for t in range(1, T):
        xi += (a[t - 1][:, None] * A * (B[:, x[t]] * b[t])[None]) / c[t]
    return gamma, xi, float(np.log(c).sum()), a


def baum_welch(X, K, M, seed, iters=300, tol=1e-6):
    r = np.random.default_rng(seed)
    pi = r.dirichlet(np.ones(K)); A = r.dirichlet(np.ones(K) * 1, size=K) * 0.2 + np.eye(K) * 0.8
    A /= A.sum(1, keepdims=True); B = r.dirichlet(np.ones(M), size=K)
    hist = []
    for it in range(iters):
        g0, xs, gs_obs, ll = np.zeros(K), np.zeros((K, K)), np.zeros((K, M)), 0.0
        for x in X:
            g, xi, l, _ = forward_backward(x, pi, A, B)
            g0 += g[0]; xs += xi; ll += l
            for m in range(M): gs_obs[:, m] += g[x == m].sum(0)
        hist.append(ll)
        pi = g0 / g0.sum(); A = xs / xs.sum(1, keepdims=True); B = (gs_obs + 1e-6) / (gs_obs + 1e-6).sum(1, keepdims=True)
        if it > 0 and abs(hist[-1] - hist[-2]) < tol * abs(hist[-1]): break
    return pi, A, B, hist


def viterbi(x, pi, A, B):
    T, K = len(x), len(pi)
    lA, lB = np.log(A + 1e-300), np.log(B + 1e-300)
    w = np.log(pi + 1e-300) + lB[:, x[0]]; back = np.zeros((T, K), int)
    for t in range(1, T):
        s = w[:, None] + lA; back[t] = s.argmax(0); w = s.max(0) + lB[:, x[t]]
    path = [int(w.argmax())]
    for t in range(T - 1, 0, -1): path.append(int(back[t, path[-1]]))
    return np.array(path[::-1]), float(w.max())


Xtr = [seqs[i] for i in tr_idx]
fits = [baum_welch(Xtr, 3, len(OBS), SEED + s) for s in range(8)]
pi_h, A_h, B_h, hist = max(fits, key=lambda f: f[3][-1])
# label switching: map learned states to true states by matching emission rows (Hungarian, L1 distance)
cost = np.abs(B_h[:, None, :] - B_TRUE[None]).sum(-1)
_, perm = linear_sum_assignment(cost)
order = np.argsort(perm)
pi_h, A_h, B_h = pi_h[order], A_h[np.ix_(order, order)], B_h[order]

# hmmlearn cross-check of the log-likelihood with the learned parameters
try:
    from hmmlearn.hmm import CategoricalHMM
    h = CategoricalHMM(n_components=3); h.startprob_, h.transmat_, h.emissionprob_ = pi_h, A_h, B_h; h.n_features = len(OBS)
    ll_lib = float(sum(h.score(seqs[i].reshape(-1, 1)) for i in te_idx))
except ImportError:      # library optional
    ll_lib = None


def state_metrics(z, p):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    return {"accuracy": float(accuracy_score(z, p)), "macro_f1": float(f1_score(z, p, average="macro")),
            "per_state_recall": {STATES[k]: float(np.mean(p[z == k] == k)) if np.any(z == k) else None for k in range(3)},
            "confusion": confusion_matrix(z, p, labels=[0, 1, 2]).tolist()}


zt = np.concatenate([zs[i] for i in te_idx])
vit = np.concatenate([viterbi(seqs[i], pi_h, A_h, B_h)[0] for i in te_idx])
post = np.concatenate([forward_backward(seqs[i], pi_h, A_h, B_h)[0].argmax(1) for i in te_idx])
filt = np.concatenate([forward_backward(seqs[i], pi_h, A_h, B_h)[3].argmax(1) for i in te_idx])
vit_true = np.concatenate([viterbi(seqs[i], PI_TRUE, A_TRUE, B_TRUE)[0] for i in te_idx])

# baseline 1: per-device rule (no memory): state = argmax_k P(x_t | k)
iid = np.concatenate([B_h[:, seqs[i]].argmax(0) for i in te_idx])
# baseline 2: moving window of the last 30 devices -> thresholds on SCRAP and REWORK rates chosen on validation
def window_rule(x, w, ts, tr):
    out = np.zeros(len(x), int)
    for t in range(len(x)):
        seg = x[max(0, t - w + 1):t + 1]
        s, r = np.mean(seg == 2), np.mean(seg == 1)
        out[t] = 2 if s >= ts else (1 if r >= tr else 0)
    return out
best = None
for w in (20, 30, 50):
    for ts in np.arange(0.2, 0.6, 0.05):
        for tr in np.arange(0.15, 0.45, 0.05):
            acc = np.mean(np.concatenate([window_rule(seqs[i], w, ts, tr) for i in va_idx]) == np.concatenate([zs[i] for i in va_idx]))
            if best is None or acc > best[0]: best = (acc, w, ts, tr)
win = np.concatenate([window_rule(seqs[i], *best[1:]) for i in te_idx])

# next-device prediction: average predictive log-likelihood per device on the test shifts
counts = np.ones((len(OBS), len(OBS)))
for x in Xtr:
    for a, b in zip(x[:-1], x[1:]): counts[a, b] += 1
MC = counts / counts.sum(1, keepdims=True)
freq = np.bincount(np.concatenate(Xtr), minlength=len(OBS)) + 1; freq = freq / freq.sum()
T_te = sum(len(seqs[i]) for i in te_idx)
ll_iid = float(sum(np.log(freq[seqs[i]]).sum() for i in te_idx)) / T_te
ll_mc = float(sum(np.log(freq[seqs[i][0]]) + np.log(MC[seqs[i][:-1], seqs[i][1:]]).sum() for i in te_idx)) / T_te
ll_hmm = float(sum(forward_backward(seqs[i], pi_h, A_h, B_h)[2] for i in te_idx)) / T_te
ll_true = float(sum(forward_backward(seqs[i], PI_TRUE, A_TRUE, B_TRUE)[2] for i in te_idx)) / T_te

# online alarm: forward filter P(FAULT | x_1..t) > 0.5 -> delay after each true fault onset
delays, false_alarms, n_onsets = [], 0, 0
for i in te_idx:
    a = forward_backward(seqs[i], pi_h, A_h, B_h)[3]; alarm = a[:, 2] > 0.5; z = zs[i]
    onsets = [t for t in range(1, len(z)) if z[t] == 2 and z[t - 1] != 2] + ([0] if z[0] == 2 else [])
    n_onsets += len(onsets)
    for o in onsets:
        hit = np.nonzero(alarm[o:])[0]
        if len(hit) and (o + hit[0] < len(z)) and z[o + hit[0]] == 2: delays.append(int(hit[0]))
    false_alarms += int(np.sum(alarm & (z != 2) & np.r_[True, ~alarm[:-1]]))

R["hmm"] = {"restarts": 8, "em_iterations": len(hist), "train_loglik_history": hist,
            "pi": pi_h, "A": A_h, "B": B_h, "A_true": A_TRUE, "B_true": B_TRUE, "pi_true": PI_TRUE,
            "A_abs_error_mean": float(np.abs(A_h - A_TRUE).mean()), "B_abs_error_mean": float(np.abs(B_h - B_TRUE).mean()),
            "test_loglik_scratch": ll_hmm * T_te, "test_loglik_hmmlearn": ll_lib}
R["decoding_test"] = {"Viterbi (learned HMM)": state_metrics(zt, vit), "Forward-backward posterior (learned HMM)": state_metrics(zt, post),
                      "Forward filtering, online (learned HMM)": state_metrics(zt, filt),
                      "Viterbi (true parameters, upper bound)": state_metrics(zt, vit_true),
                      "Per-device rule, no memory": state_metrics(zt, iid),
                      f"Moving window ({best[1]} devices)": state_metrics(zt, win)}
R["window_rule"] = {"window": best[1], "scrap_threshold": round(float(best[2]), 2), "rework_threshold": round(float(best[3]), 2)}
R["prediction_loglik_per_device"] = {"Independent frequencies": ll_iid, "Markov chain (observed)": ll_mc, "HMM (learned)": ll_hmm, "HMM (true parameters)": ll_true}
R["fault_alarm"] = {"fault_onsets": n_onsets, "onsets_detected": len(delays), "median_delay_devices": float(np.median(delays)) if delays else None,
                    "mean_delay_seconds": float(np.mean(delays) * DT) if delays else None, "false_alarm_episodes": false_alarms}
for n, m in R["decoding_test"].items(): print(f"{n:45s} acc {m['accuracy']:.3f} F1 {m['macro_f1']:.3f}")
print(R["prediction_loglik_per_device"], R["fault_alarm"], "A err", R["hmm"]["A_abs_error_mean"], "B err", R["hmm"]["B_abs_error_mean"], "ll", ll_hmm * T_te, ll_lib)

# ---------------- figures
i0 = te_idx[0]; x0, z0 = seqs[i0], zs[i0]
fb0 = forward_backward(x0, pi_h, A_h, B_h)[0]; v0 = viterbi(x0, pi_h, A_h, B_h)[0]
fig, ax = plt.subplots(3, 1, figsize=(10, 5.2), sharex=True)
tt = np.arange(len(x0)) * DT / 60
ax[0].scatter(tt, x0, s=4, c=np.array(["#059669", "#d97706", "#dc2626", "#111827"])[x0]); ax[0].set_yticks(range(4)); ax[0].set_yticklabels(OBS, fontsize=7)
ax[0].set_title("Observed WaferSense decisions (test shift)")
for k, c in zip(range(3), ["#059669", "#d97706", "#dc2626"]): ax[1].plot(tt, fb0[:, k], color=c, lw=1, label=STATES[k])
ax[1].set_ylabel("P(state | all x)"); ax[1].legend(fontsize=7, ncol=3, loc="upper right"); ax[1].set_title("Forward-backward posterior")
ax[2].step(tt, z0, where="post", color="#111827", lw=1.5, label="true state"); ax[2].step(tt, v0 + 0.06, where="post", color="#1d4ed8", lw=1, label="Viterbi path")
ax[2].set_yticks(range(3)); ax[2].set_yticklabels(STATES, fontsize=7); ax[2].legend(fontsize=7, loc="upper right"); ax[2].set_xlabel("time (minutes)")
save_fig(fig, "u4_decoding")

fig, ax = plt.subplots(1, 3, figsize=(10.5, 3))
ax[0].plot(hist, "o-", ms=2); ax[0].set_xlabel("EM iteration"); ax[0].set_ylabel("training log-likelihood"); ax[0].set_title("Baum-Welch convergence")
for a, M, title in ((ax[1], A_TRUE, "True A"), (ax[2], A_h, "Learned A")):
    a.imshow(M, cmap="Blues", vmin=0, vmax=1); a.grid(False)
    for i in range(3):
        for j in range(3): a.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.5 else "black")
    a.set_xticks(range(3)); a.set_yticks(range(3)); a.set_xticklabels(["N", "D", "F"]); a.set_yticklabels(["N", "D", "F"]); a.set_title(title)
save_fig(fig, "u4_learning")

save_results("unit4", R)
