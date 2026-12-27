"""機種ごとの違い（画素の大きさ・ノイズ・月の写る大きさ）を求める。

α7 IV は実測値を使う。ほかの機種は、画素の大きさを撮影情報から、ノイズを写真そのものから求める。
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np

from .rawio import CROP, load_crop, read_exif

KNOWN = {"ILCE-7M4": dict(pixel_um=5.12, noise=(0.655, 6.0, 250))}
PROBE = 3  # ノイズと月の大きさを調べる枚数


def _num(s):
    a, _, b = str(s).partition("/")
    try: return float(a) / float(b or 1)
    except (ValueError, ZeroDivisionError): return 0.0


def pixel_pitch(ex, width):
    """画素の間隔[um]。35mm 換算の焦点距離から、使われたセンサーの幅を逆算する。"""
    if ex.get("Model") in KNOWN: return KNOWN[ex["Model"]]["pixel_um"]
    f, f35 = _num(ex.get("FocalLength")), _num(ex.get("FocalLengthIn35mmFilm"))
    if f > 0 and f35 > 0:
        k = f35 / f; mm = 23.5 if 1.45 < k < 1.6 else 35.9 / k
    else:  # 望遠鏡などで焦点距離が記録されていない場合は、機種名から判断する
        dx = re.search(r"NIKON (D[357]\d{3}|D\d0|D[1235]00S?|D40X|Z ?(30|50(_?2)?|fc))\s*$", ex.get("Model", ""), re.I)
        mm = 23.5 if dx else 35.9
    return round(mm * 1000 / width, 3)


def noise_model(crop, tile=16):
    """1 枚の写真から (信号に比例する分散の傾き, 読み出しノイズの分散) を求める。

    2 階差分はなだらかな模様をほぼ消し、独立なノイズだけを一定の倍率で残す。
    残った模様は値を大きくするだけなので、月面のうち模様の少ない場所（下位 10%）を使う。1.1 は下位を選ぶことの補正。
    """
    k = np.outer([1, -2, 1], [1, -2, 1]).astype(np.float32); V, M, D = [], [], []
    for a, b in ((0, 1), (1, 0)):
        g = crop.cfa[a::2, b::2].astype(np.float32) - crop.black; h, w = (n // tile * tile for n in g.shape); y, x = np.mgrid[:h, :w]
        mean = lambda z: z[:h, :w].reshape(h // tile, tile, w // tile, tile).mean((1, 3)).ravel()
        V.append(mean(cv2.filter2D(g, -1, k) ** 2 / 36)); M.append(mean(g)); D.append(mean(np.hypot(y - crop.center[0] / 2, x - crop.center[1] / 2)))
    V, M, D = map(np.concatenate, (V, M, D)); r = crop.radius / 2; sky, moon = D > r + 25, D < r * .85
    read = float(np.median(V[sky])) if sky.sum() > 20 else 0.0; base = float(np.median(M[sky])) if sky.sum() > 20 else 0.0
    return 1.1 * float(np.percentile((V[moon] - read) / np.maximum(M[moon] - base, 1), 10)), read


def crop_size(diameter):
    """月が収まる切り出しの一辺。普段は CROP のままで、月が大きく写っている時だけ広げる。"""
    return CROP if diameter * 1.01 <= CROP - 16 else int(np.ceil((diameter * 1.02 + 190) / 64)) * 64


def profile(paths, cfg, cache):
    """撮影全体に共通の条件 dict(size, pixel_um, noise)。フレームごとには変えない。"""
    st = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths[:12]]
    memo = Path(cache) / "camera.json"; tag = [2, st]
    try: got = json.loads(memo.read_text(encoding="utf8")); got = got["value"] if got["tag"] == json.loads(json.dumps(tag)) else None
    except (OSError, ValueError, KeyError): got = None
    if got is None:
        crops, ex = [], {}
        for p in paths[:12]:  # 雲などで読めない写真は飛ばす
            try: c = load_crop(p, None)
            except Exception: continue
            ex = ex or read_exif(p); crops.append((c, _num(read_exif(p)["ISOSpeedRatings"]) or 100.0))
            if len(crops) == PROBE or ex.get("Model") in KNOWN: break
        got = dict(size=crop_size(max(2 * c.radius for c, _ in crops)) if crops else CROP, **KNOWN["ILCE-7M4"])
        if crops and ex.get("Model") not in KNOWN:
            n = [(g / i * 100, r) for (g, r), i in ((noise_model(c), i) for c, i in crops)]
            got.update(pixel_um=pixel_pitch(ex, crops[0][0].width), noise=(round(float(np.median([g for g, _ in n])), 4), round(float(np.median([r for _, r in n])), 2), 100))
        if crops: memo.write_text(json.dumps(dict(tag=tag, value=got)), encoding="utf8")
    got = dict(got, noise=tuple(got["noise"]))
    if cfg.pixel_um: got["pixel_um"] = cfg.pixel_um
    if cfg.noise_gain: got["noise"] = (cfg.noise_gain, cfg.noise_read, cfg.noise_iso)
    return got
