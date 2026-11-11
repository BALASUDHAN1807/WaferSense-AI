"""Build the WaferSense Defect Feature Dataset used by the 21CSC305P units.

    PYTHONPATH=src python ml_course/extract_features.py

Replays the deterministic synthetic generator (same seeds as `run_project.py generate`)
so every defect has its EXACT scene-resolution mask, then measures 18 numeric features
per defect instance. One row = one defect on one IC device.

Targets: defect_type (crack, scratch, contamination, chip, missing_pin)
         verdict     (PASS, REWORK, SCRAP) from configs/quality_rules.yaml
Splits follow the camera-frame splits of the main project (no leakage).
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from qc import config as C
from qc.build_dataset import SPLIT_SEEDS

SPLIT_SIZES = {"train": 500, "val": 100, "test": 150}   # as in run_project.py generate
from qc.quality import judge_defect, measure_mask
from qc.synth import render_scene

OUT = Path(__file__).resolve().parent / "data" / "wafersense_defects.csv"


def defect_features(img, gray, hsv, sobel, dev, mask):
    m = measure_mask(mask)
    ys, xs = np.nonzero(mask)
    m8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in contours) / C.PX_PER_MM
    hull_area = sum(cv2.contourArea(cv2.convexHull(c)) for c in contours)
    n_parts = cv2.connectedComponents(m8)[0] - 1
    area_px = float(len(xs))
    ring = cv2.dilate(m8, np.ones((7, 7), np.uint8)).astype(bool) & ~mask & dev.footprint
    if ring.sum() < 5:
        ring = cv2.dilate(m8, np.ones((7, 7), np.uint8)).astype(bool) & ~mask
    x1, y1, x2, y2 = dev.box
    cx, cy = xs.mean(), ys.mean()
    side = max(x2 - x1, y2 - y1)
    edge = min(cx - x1, x2 - cx, cy - y1, y2 - cy) / side
    centre = math.hypot(cx - (x1 + x2) / 2, cy - (y1 + y2) / 2) / side
    return {
        "area_mm2": m.area_mm2, "length_mm": m.length_mm, "width_mm": m.width_mm,
        "aspect_ratio": m.length_mm / max(m.width_mm, 1e-6),
        "perimeter_mm": perim,
        "compactness": 4 * math.pi * area_px / max((perim * C.PX_PER_MM) ** 2, 1e-6),
        "solidity": area_px / max(hull_area, area_px),
        "extent": m.area_mm2 / max(m.length_mm * m.width_mm, 1e-6),
        "n_parts": n_parts,
        "mean_gray": float(gray[mask].mean()), "std_gray": float(gray[mask].std()),
        "contrast": float(gray[mask].mean() - gray[ring].mean()),
        "mean_saturation": float(hsv[..., 1][mask].mean()),
        "mean_hue": float(hsv[..., 0][mask].mean()),
        "edge_strength": float(sobel[mask].mean()),
        "edge_distance": float(edge), "centre_distance": float(centre),
        "body_mm": dev.body_mm,
    }


def main():
    rules = yaml.safe_load((C.ROOT / "configs" / "quality_rules.yaml").read_text())
    rows = []
    for split in ("train", "val", "test"):
        rng = np.random.default_rng(SPLIT_SEEDS[split] + C.SEED)
        saved_check = 0
        for i in range(SPLIT_SIZES[split]):
            scene = render_scene(rng)
            name = f"{split}_{i:04d}"
            if i < 3:   # the replay must reproduce the saved frames exactly
                saved = cv2.imread(str(C.SCENE_DIR / split / "images" / f"{name}.png"))
                if saved is not None:
                    assert np.array_equal(saved, scene.image), f"replay mismatch at {name}"
                    saved_check += 1
            img = scene.image
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            sobel = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
            for k, dev in enumerate(scene.devices):
                if split == "train":                       # consume the same random numbers as the builder
                    rng.uniform([-0.04, -0.04, -0.08], [0.04, 0.04, 0.08])
                for j, d in enumerate(dev.defects):
                    if not d.mask.any():
                        continue
                    f = defect_features(img, gray, hsv, sobel, dev, d.mask)
                    verdict, _ = judge_defect(d.cls, measure_mask(d.mask), rules)
                    rows.append({"defect_id": f"{name}_d{k}_{j}", "frame": name, "device": f"{name}_d{k}",
                                 "split": split, **{kk: round(float(v), 5) for kk, v in f.items()},
                                 "defect_type": d.cls, "verdict": verdict})
        print(split, "replay verified on", saved_check, "frames")
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.shape, df.split.value_counts().to_dict())
    print(df.defect_type.value_counts().to_dict(), df.verdict.value_counts().to_dict())


if __name__ == "__main__":
    main()
