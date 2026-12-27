"""自動判断が、乗り換えるべき時に乗り換えるか。実写の複製に、強いぼけや光跡をわざと加えて確かめる。

python scripts/advise_check.py <ARWフォルダ> <作業フォルダ> [blur|trail ...]
"""
import copy, sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from syzyply.advise import advise
from syzyply.config import Config
from syzyply.pipeline import rank, score_all
from syzyply.rawio import read_crop, save_crop


def blurred(c, i, rng):
    z = c.cfa.astype(np.float32); s = 3.0 / 2  # 色ごとの平面で 1.5px = 元の画素で 3px
    for y in (0, 1):
        for x in (0, 1): z[y::2, x::2] = cv2.GaussianBlur(z[y::2, x::2], (0, 0), s)
    v = np.maximum(z - c.black, 0) * .655 + 6; z += rng.normal(0, 1, z.shape) * np.sqrt(v)  # ぼかしで消えたノイズを戻す
    return z


def trail(c, i, rng, level=250):
    z = c.cfa.astype(np.float32); m = np.zeros(z.shape, np.float32); a = rng.uniform(0, np.pi); p = np.array(c.center[::-1]) + rng.uniform(-150, 150, 2); d = 900 * np.array([np.cos(a), np.sin(a)])
    cv2.line(m, tuple(int(v) for v in p - d), tuple(int(v) for v in p + d), 1.0, 5); return z + cv2.GaussianBlur(m, (0, 0), 1.2) * level


if __name__ == "__main__":
    src, work = Path(sys.argv[1]), Path(sys.argv[2]); cache = work / "cache"; cfg = replace(Config(), blur_reject=1e-6); rows = score_all(src, cfg, cache, lambda *_: None)
    FX = dict(blur=blurred, trail=trail, flash=lambda c, i, rng: trail(c, i, rng, 2500))  # flash は位置合わせを壊すほど明るい
    for kind in sys.argv[3:] or FX:
        q = copy.deepcopy(rows); rng = np.random.default_rng(0)
        bad = q[len(q) // 2:] if kind == "blur" else [q[i] for i in rng.choice(len(q), max(3, len(q) // 5), replace=False)]
        for i, r in enumerate(bad):
            c = read_crop(r["crop"]); z = FX[kind](c, i, rng); c.cfa = np.round(np.clip(z, 0, 65535)).astype(np.uint16)
            p = cache / f"{r['name']}.{kind}.npz"; save_crop(p, c); r.update(crop=str(p), key=r["key"] + kind, digest=r["digest"] + kind)
            if kind == "blur": r["metrics"] = {k: v * .3 for k, v in r["metrics"].items()}
        print(f"== {kind}: {len(q)}枚中 {len(bad)}枚を劣化", flush=True); advise(rank(q, cfg), cfg, cache)
