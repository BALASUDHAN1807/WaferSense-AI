"""Run the deployed WaferSense ONNX pipeline on every TEST frame and record, for each ground-truth
device, the true decision and the system's predicted decision (MISSED if not detected).
Used as the observation pool of the Unit 4 production-line sequence.

    PYTHONPATH=src python ml_course/device_predictions.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy" / "vercel"))
from qc import config as C          # noqa: E402
from qc.evaluate import match       # noqa: E402
from qc_lite import LiteEngine      # noqa: E402

eng = LiteEngine()
ann = json.loads((C.ANNOTATION_DIR / "test.json").read_text())
rows = []
for sc in ann["scenes"]:
    r, _ = eng.inspect(Image.open(C.DATASET_DIR / sc["image"]))
    gts = sc["devices"]
    pairs = dict(match([g["box"] for g in gts], [d["box"] for d in r["devices"]]))
    for i, g in enumerate(gts):
        pred = r["devices"][pairs[i]]["decision"] if i in pairs else "MISSED"
        rows.append({"device": g["crop"], "true_decision": g["decision"], "predicted_decision": pred})
df = pd.DataFrame(rows)
out = Path(__file__).resolve().parent / "data" / "wafersense_test_device_predictions.csv"
df.to_csv(out, index=False)
print(len(df), "devices; accuracy", round((df.true_decision == df.predicted_decision).mean(), 4))
print(pd.crosstab(df.true_decision, df.predicted_decision))
