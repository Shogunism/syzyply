"""鮮鋭度指標。入力はリニアの緑 (明るさ正規化済み) とマスク。大きいほど鮮鋭。

新しい指標は @metric を付けた関数を足すだけで評価対象になる。
2 次の指標はノイズ分散に比例して増えるため、quad=True のものは noise_gain で
「単位ノイズが指標に与える量」を測って差し引く。
"""
import cv2
import numpy as np

REGISTRY = {}


def metric(name, quad=False):
    def deco(f):
        REGISTRY[name] = (f, quad)
        return f
    return deco


def _m(a, mask):
    return float(a[mask].mean())


@metric("laplacian", quad=True)
def laplacian(g, m):
    return _m(cv2.Laplacian(g, cv2.CV_32F, ksize=1) ** 2, m)


@metric("tenengrad", quad=True)
def tenengrad(g, m):
    return _m(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2, m)


@metric("brenner", quad=True)
def brenner(g, m):
    a = np.zeros_like(g)
    a[1:-1, 1:-1] = (g[1:-1, 2:] - g[1:-1, :-2]) ** 2 + (g[2:, 1:-1] - g[:-2, 1:-1]) ** 2
    return _m(a, m)


@metric("rms_contrast", quad=True)
def rms_contrast(g, m):
    mu = cv2.GaussianBlur(g, (0, 0), 8)
    return _m((g - mu) ** 2, m)


@metric("bandpower", quad=True)
def bandpower(g, m):
    """周期およそ 4-10px の帯域。回折限界内で、かつノイズが支配しない範囲。"""
    return _m((cv2.GaussianBlur(g, (0, 0), 0.9) - cv2.GaussianBlur(g, (0, 0), 1.8)) ** 2, m)


@metric("helmli_mean")
def helmli_mean(g, m, k=5):
    mu = cv2.blur(g, (k, k))
    r = np.maximum(mu, 1e-3) / np.maximum(g, 1e-3)
    return _m(np.maximum(r, 1 / r), m) - 1


@metric("mfgs")
def mfgs(g, m):
    f = cv2.medianBlur(g, 3)
    grad = lambda a: np.abs(np.diff(a, axis=1))[:-1] + np.abs(np.diff(a, axis=0))[:, :-1]
    s, t, mm = grad(g).astype(np.float64), grad(f).astype(np.float64), m[:-1, :-1]
    s, t = s[mm].sum(), t[mm].sum()
    # ぼけるほど中央値フィルタで変わらず 1 に近づくので反転し、大きいほど鮮鋭とする
    return -2 * s * t / (s * s + t * t)


@metric("helmli_smooth")
def helmli_smooth(g, m):
    return helmli_mean(cv2.GaussianBlur(g, (0, 0), 0.9), m)


@metric("mfgs_smooth")
def mfgs_smooth(g, m):
    return mfgs(cv2.GaussianBlur(g, (0, 0), 0.9), m)


def noise_gain(size=512, seed=0):
    """CFA 上の単位白色ノイズが線形補間を経て各 2 次指標に与える値。"""
    from .develop import green_linear
    n = np.random.default_rng(seed).normal(0, 1, (size, size)).astype(np.float32)
    g = green_linear(n)
    m = np.zeros(g.shape, bool); m[32:-32, 32:-32] = True
    return {k: f(g, m) for k, (f, q) in REGISTRY.items() if q}


def evaluate(g, mask, noise_var=0.0, gains=None):
    out = {}
    for k, (f, q) in REGISTRY.items():
        out[k] = f(g, mask) - (gains[k] * noise_var if q and gains else 0.0)
    return out


def limb_width(g, center, radius, nbins=16):
    """月の縁のエッジ幅[px]（方位別）。内部の模様に依存しない独立な鮮鋭度の物差し。"""
    from scipy.ndimage import map_coordinates
    th = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    rr = np.arange(-12, 12.01, 0.25)
    P = map_coordinates(g, [center[0] + (radius + rr)[:, None] * np.sin(th), center[1] + (radius + rr)[:, None] * np.cos(th)], order=1)
    out = []
    for b in range(nbins):
        q = P[:, b * 1440 // nbins:(b + 1) * 1440 // nbins]
        d = -np.diff(q, axis=0)                      # 半径方向の微分 = 線広がり関数
        pk = np.argmax(cv2.GaussianBlur(d, (1, 13), 2), axis=0)
        acc = np.zeros(33); n = 0
        for j, k in enumerate(pk):
            if 16 <= k < d.shape[0] - 16:
                acc += d[k - 16:k + 17, j]; n += 1
        if n < 20:
            out.append(np.nan); continue
        acc -= np.minimum(acc[:4].mean(), acc[-4:].mean()); acc = np.maximum(acc, 0)
        x = (np.arange(33) - 16) * 0.25
        c = (acc * x).sum() / acc.sum()
        out.append(2.355 * np.sqrt((acc * (x - c) ** 2).sum() / acc.sum()))
    return np.array(out)
