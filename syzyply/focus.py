"""絶対的なピント判定。月の縁のぼけ幅を、同じ F 値で完全に合焦した理想像の計算値と比べる。

フレーム同士の比較だけでは「全部が同じくらい甘い」素材を見抜けないため、選別とは別に行う。
大気のゆらぎや縁の地形でも幅は広がるので、原因まではこの値だけで特定できない。
"""
import warnings
from functools import lru_cache
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import ndtr


def edge_sigma(cfa, center, radius, sector=3, every=9):
    """補間していない緑の生画素から、縁のぼけ幅 sigma[px] の中央値を求める。"""
    g = np.zeros(cfa.shape, bool); g[0::2, 1::2] = g[1::2, 0::2] = True
    y, x = np.nonzero(g); r = np.hypot(y - center[0], x - center[1]) - radius
    k = np.abs(r) < 14; r, v = r[k], cfa[y[k], x[k]].astype(float)
    th = np.degrees(np.arctan2(y[k] - center[0], x[k] - center[1])); amp = np.median(v[r < -5])
    f = lambda r, b, s, p, r0, w: b + (p + s * (r0 - r)) * ndtr((r0 - r) / abs(w)); o = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in range(-180, 180, every):
            m = (th >= t) & (th < t + sector)
            try:
                q = curve_fit(f, r[m], v[m], [2, 5, amp, 0, 1.2])[0]
                if abs(q[3]) < 6: o.append(abs(q[4]))
            except (RuntimeError, ValueError, TypeError):
                pass
    return float(np.median(o)) if len(o) >= 10 else float("nan")


@lru_cache(maxsize=8)
def ideal_sigma(fnumber, pixel_um=5.12, size=640, radius=280.0):
    from .finish import mtf
    y, x = np.mgrid[:size, :size]; c = size / 2
    d = np.clip(radius + .5 - np.hypot(y - c, x - c), 0, 1) * 600.0  # 画素の面積平均を含む円盤
    H, _ = mtf(d.shape, 1, fnumber, 0, pixel_um)
    px = np.abs(np.sinc(np.fft.rfftfreq(size)[None]) * np.sinc(np.fft.fftfreq(size)[:, None]))
    return edge_sigma(np.fft.irfft2(np.fft.rfft2(d) * H / px, d.shape), (c, c), radius)


def verdict(ratio):
    if not np.isfinite(ratio): return "判定不可"
    return "良好" if ratio < 1.3 else "やや甘い" if ratio < 2.0 else "ピンぼけ"
