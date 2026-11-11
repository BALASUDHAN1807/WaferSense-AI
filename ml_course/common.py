"""Shared helpers for the 21CSC305P unit experiments (data loading, splits, plotting, results)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "wafersense_defects.csv"
FIG = HERE / "figures"
RES = HERE / "results"
SEED = 42

TYPES = ["crack", "scratch", "contamination", "chip", "missing_pin"]
VERDICTS = ["PASS", "REWORK", "SCRAP"]
FEATURES = ["area_mm2", "length_mm", "width_mm", "aspect_ratio", "perimeter_mm", "compactness", "solidity", "extent",
            "n_parts", "mean_gray", "std_gray", "contrast", "mean_saturation", "mean_hue", "edge_strength",
            "edge_distance", "centre_distance", "body_mm"]
PALETTE = ["#1d4ed8", "#d97706", "#059669", "#dc2626", "#7c3aed", "#0891b2", "#64748b"]

plt.rcParams.update({"figure.dpi": 160, "savefig.dpi": 160, "font.size": 9, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.prop_cycle": matplotlib.cycler(color=PALETTE)})


def load(url_or_path: str | Path = DATA) -> pd.DataFrame:
    return pd.read_csv(url_or_path)


def splits(df):
    return df[df.split == "train"], df[df.split == "val"], df[df.split == "test"]


class Standardiser:
    """z-score scaling fitted on the TRAINING split only."""
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


def save_fig(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_results(name, obj):
    RES.mkdir(exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=conv))


def cls_metrics(y, p, labels):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, labels=labels, average="macro"),
            "per_class": {l: {"precision": pr[i], "recall": rc[i], "f1": f1[i], "support": int(sup[i])} for i, l in enumerate(labels)},
            "confusion": confusion_matrix(y, p, labels=labels).tolist()}
