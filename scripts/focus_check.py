"""絶対的なピントの検査。補間なしの緑の生画素で縁のぼけ幅を測り、F14の理論上の理想像と比べる。"""
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import curve_fit
from scipy.special import ndtr
from common import *
from syzyply.finish import mtf
G = np.zeros((1344, 1344), bool); G[0::2, 1::2] = G[1::2, 0::2] = True
def width(a, c, rad, step=3):
    y, x = np.nonzero(G); r = np.hypot(y - c[0], x - c[1]) - rad; k = abs(r) < 14; v = a[y[k], x[k]]; th = np.degrees(np.arctan2(y[k] - c[0], x[k] - c[1])); r = r[k]; o = []
    f = lambda r, b, s, p, r0, w: b + (p + s * (r0 - r)) * ndtr((r0 - r) / abs(w))
    for t in range(-180, 180, step):
        m = (th >= t) & (th < t + step)
        try: q = curve_fit(f, r[m], v[m], [2, 5, 400, 0, 1.2])[0]; o.append(abs(q[4]) if abs(q[3]) < 6 else np.nan)
        except Exception: o.append(np.nan)
    return np.nanpercentile(o, [10, 25, 50, 75])
def one(i):
    c = read_crop(ROOT / f"cache/crops/{NAMES[i]}.npz"); return width(c.cfa.astype(np.float32) - c.black, c.center, c.radius)
def ideal(fn):
    y, x = np.mgrid[:1344, :1344]; d = np.clip(R + .5 - np.hypot(y - 672, x - 672), 0, 1) * 600.0
    # 画素開口は上の面積計算に含まれるので、mtf の画素分を割り戻す
    H, _ = mtf(d.shape, 1, fn, 0); px = np.abs(np.sinc(np.fft.rfftfreq(1344)[None]) * np.sinc(np.fft.fftfreq(1344)[:, None]))
    im = np.fft.irfft2(np.fft.rfft2(d) * H / px, d.shape); return width(im + np.random.default_rng(0).normal(0, 1, d.shape) * np.sqrt(np.clip(im, 0, None) * .655 + 6), (672, 672), R)
if __name__ == "__main__":
    idx = list(range(0, 23, 5)) + list(range(23, 130, 3)) + [NAMES.index(n) for n in ("DSC04017", "DSC04016", "DSC04023")]
    with ProcessPoolExecutor(6) as ex: r = np.array(list(ex.map(one, idx))); t = [ideal(14.0)]
    b = np.array(idx) < 23
    print("edge sigma px [10%,25%,50%,75% of limb sectors]"); print("ideal F14 in focus", t[0].round(2)); print("first 23   ", np.median(r[b], 0).round(2)); print("other 107  ", np.median(r[~b], 0).round(2), "range of medians", r[~b][:, 2].min().round(2), r[~b][:, 2].max().round(2)); print("top3 frames", r[-3:].round(2).tolist())
