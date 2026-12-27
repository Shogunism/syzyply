import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2, numpy as np
cv2.setNumThreads(1)
from syzyply.develop import green_linear
from syzyply.rawio import read_crop
FRAMES = [f for f in json.loads((ROOT / "reports/v1_frames.json").read_text()) if f["ok"]]
NAMES = [f["name"] for f in FRAMES]
R = float(np.median([f["radius"] for f in FRAMES]))
GAIN_VAR, READ_VAR = 0.655, 6.0  # V2 の実測


def load_green(name):
    c = read_crop(ROOT / f"cache/crops/{name}.npz")
    return green_linear(c.cfa, c.black), c
