"""RAW（ソニー ARW・ニコン NEF）の読み取り（常に読み取り専用）と月の切り出し。"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import exifread
import numpy as np
import rawpy

RAW_EXTS = (".arw", ".nef")
CROP = 1344  # 月の直径 約1140px に余白を加えた偶数サイズ


@dataclass
class MoonCrop:
    cfa: np.ndarray      # uint16, 黒レベル込みのベイヤー配列
    origin: tuple        # (y, x) 可視領域内の左上。偶数なのでベイヤー位相は不変
    center: tuple        # (y, x) 切り出し内での月中心
    radius: float
    black: float
    white: float
    width: int = 0       # 元の画像の幅（画素の大きさを求めるのに使う）


def read_exif(path):
    with open(path, "rb") as f:
        t = exifread.process_file(f, details=False)
    keys = ["Image Model", "EXIF DateTimeOriginal", "EXIF SubSecTimeOriginal", "EXIF ExposureTime",
            "EXIF FNumber", "EXIF ISOSpeedRatings", "EXIF FocalLength", "EXIF LensModel",
            "Image Make", "EXIF FocalLengthIn35mmFilm"]
    return {k.split(" ", 1)[1]: str(t.get(k, "")) for k in keys}


def green_half(cfa):
    """RGGB の 2 つの緑平面（独立したノイズを持つ）。"""
    return cfa[0::2, 1::2], cfa[1::2, 0::2]


def fit_limb(img, thr):
    """2 値化輪郭に円を最小二乗で当てはめる（外れ値は反復除去）。"""
    m = (cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5) > thr).astype(np.uint8)
    cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not cs:
        raise ValueError("月が見つかりません")
    p = max(cs, key=cv2.contourArea)[:, 0].astype(float)
    for _ in range(4):
        A = np.c_[2 * p, np.ones(len(p))]
        s = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
        r = np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)
        e = np.hypot(p[:, 0] - s[0], p[:, 1] - s[1]) - r
        p = p[np.abs(e) < max(3 * e.std(), 0.3)]
    return s[1], s[0], r  # y, x, r


def _bayer(r):
    """機種ごとの違いをそろえ、左上が赤の RGGB・14bit 相当・全色同じ黒レベルにする。戻り値は (画素, 黒, 白, ずらした量)。"""
    v = r.raw_image_visible
    if v is None or v.ndim != 2 or r.raw_pattern is None:
        raise ValueError("縮小 RAW（RAW S / sNEF など）には対応していません。カメラの設定を通常の RAW（サイズ L）にしてください")
    names = "".join(chr(r.color_desc[i]) for i in r.raw_pattern.ravel()); shift = {"RGGB": (0, 0), "GRBG": (0, 1), "GBRG": (1, 0), "BGGR": (1, 1)}.get(names)
    if r.raw_pattern.shape != (2, 2) or shift is None: raise ValueError("対応していないカラー配列です")
    if not np.any(r.rgb_xyz_matrix[:3]): raise ValueError("この機種の色の情報がないため、処理できません")
    lv, black, white = r.black_level_per_channel, float(np.mean(r.black_level_per_channel)), float(r.white_level)
    if len(set(lv)) > 1:
        black = float(round(black)); w = v.astype(np.int32)
        for (a, b), i in np.ndenumerate(r.raw_pattern): w[a::2, b::2] += int(black) - int(lv[i])
        v = np.clip(w, 0, 65535).astype(np.uint16)
    k = max(1, round(16383 / white))
    if k > 1: v = np.minimum(v.astype(np.uint32) * k, 65535).astype(np.uint16); black, white = black * k, white * k  # 12bit などの記録
    return v[shift[0]:, shift[1]:], black, white, shift


def load_crop(path, size=CROP):
    """月を切り出す。size=None なら月が収まる大きさにする（ノイズの測定用）。"""
    try: r = rawpy.imread(str(path)); r.raw_type  # noqa: B018  ここで中身の形式まで読めるかが分かる
    except rawpy.LibRawFileUnsupportedError: raise ValueError("この形式の RAW は読めません（ニコンの高効率 RAW には対応していません）") from None
    with r:
        v, black, white, shift = _bayer(r)
        g = v[0::2, 1::2].astype(np.float32) - black
        thr = 0.25 * np.percentile(g[g > 60], 50) if (g > 60).any() else 60
        cy, cx, rad = fit_limb(g, thr)
        cy, cx, rad = cy * 2, cx * 2 + 1, rad * 2
        size = size or max(CROP, int(2 * rad + 190) // 64 * 64 + 64)
        y0, x0 = (int(round(c - size / 2)) // 2 * 2 for c in (cy, cx))
        H, W = v.shape
        if min(cy - rad, cx - rad) < 2 or cy + rad > H - 3 or cx + rad > W - 3:
            raise ValueError("月が画面端で欠けています")
        if 2 * rad > size - 16:
            raise ValueError(f"月の直径 {2 * rad:.0f}px が切り出し {size}px に収まりません")
        # 月が端に寄って余白が足りない分は黒で埋める（y0, x0 は偶数なのでベイヤー位相は変わらない）
        cfa = np.full((size, size), int(black), v.dtype)
        ya, xa, yb, xb = max(y0, 0), max(x0, 0), min(y0 + size, H), min(x0 + size, W)
        cfa[ya - y0:yb - y0, xa - x0:xb - x0] = v[ya:yb, xa:xb]
        return MoonCrop(cfa, (y0 + shift[0], x0 + shift[1]),
                        (cy - y0, cx - x0), rad, black, white, r.sizes.width)


def save_crop(path, c):
    tmp = Path(path).with_suffix(".tmp.npz")
    np.savez(tmp, cfa=c.cfa, origin=c.origin, center=c.center, radius=c.radius, black=c.black, white=c.white)
    tmp.replace(path)


def read_crop(path):
    d = np.load(path)
    return MoonCrop(d["cfa"], tuple(d["origin"]), tuple(d["center"]), float(d["radius"]), float(d["black"]), float(d["white"]))
