"""全体位置合わせ。行列 M は「基準座標 -> フレーム座標」の 2x3 剛体変換。"""
import cv2
import numpy as np


def disk_mask(shape, center, radius):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return (y - center[0]) ** 2 + (x - center[1]) ** 2 <= radius ** 2


def highpass(img, lo=1.0, hi=12.0):
    """低域（周辺減光・透明度）とノイズを落とした位置合わせ用の画像。"""
    img = img.astype(np.float32)
    return cv2.GaussianBlur(img, (0, 0), lo) - cv2.GaussianBlur(img, (0, 0), hi)


def rigid(theta, dy, dx, center):
    """中心 center(y,x) まわりに theta[rad] 回転し (dy,dx) 移動する行列。"""
    c, s = np.cos(theta), np.sin(theta)
    cy, cx = center
    return np.array([[c, -s, cx - c * cx + s * cy + dx], [s, c, cy - s * cx - c * cy + dy]], np.float64)


def warp(img, M, shape=None, interp=cv2.INTER_LANCZOS4):
    h, w = shape or img.shape[:2]
    return cv2.warpAffine(img, M, (w, h), flags=interp | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)


def polar(img, center, radius, n_theta=2048, r_in=.25, r_out=.92):
    """月中心の極座標展開。月の回転が横方向の平行移動になる。"""
    th = np.arange(n_theta) * 2 * np.pi / n_theta; r = np.linspace(r_in, r_out, 256)[:, None] * radius
    return cv2.remap(img, (center[1] + r * np.cos(th)).astype(np.float32), (center[0] + r * np.sin(th)).astype(np.float32), cv2.INTER_LINEAR)


def coarse_rotation(ref, img, ref_center, img_center, ref_radius, img_radius):
    """0-360 度の任意の回転を総当たり相当（円周方向の FFT 相関）で求める。(角度[rad], 相関, 次点の相関)"""
    out = []
    for z, c, r in ((ref, ref_center, ref_radius), (img, img_center, img_radius)):
        p = polar(highpass(z, 2.5, 30), c, r); out.append(p - p.mean(1, keepdims=True))
    a, b = out; n = a.shape[1]; w = np.linspace(.25, .92, 256)[:, None]  # 面積に比例した重み
    c = np.fft.irfft((np.conj(np.fft.rfft(a)) * np.fft.rfft(b) * w).sum(0), n) / np.sqrt((w * a * a).sum() * (w * b * b).sum())
    k = int(np.argmax(c)); d = np.abs((np.arange(n) - k + n // 2) % n - n // 2)
    y0, y1, y2 = c[k - 1], c[k], c[(k + 1) % n]; sub = .5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    t = (k + sub) * 2 * np.pi / n
    return float((t + np.pi) % (2 * np.pi) - np.pi), float(y1), float(c[d > n // 72].max())


def register(ref, img, ref_center, img_center, radius, theta0=None, iters=60, eps=1e-7):
    """月の縁の中心で粗合わせ -> ECC（回転+平行移動）。(M, 相関係数) を返す。"""
    if theta0 is None:
        theta0 = coarse_rotation(ref, img, ref_center, img_center, radius, radius)[0]
    M = rigid(theta0, img_center[0] - ref_center[0], img_center[1] - ref_center[1], ref_center)
    mask = (disk_mask(ref.shape, ref_center, radius * 0.97) * 255).astype(np.uint8)
    # ECC の剛体モデルは 90 度を超える回転を表せないため、粗い推定で先に正立させて残差だけを解く。
    # この補間は推定にしか使わず、合成時は原画像から 1 回で変形する
    M3 = np.vstack([M, [0, 0, 1]])
    a, b = highpass(ref), highpass(warp(img, M, ref.shape, cv2.INTER_CUBIC))
    # まず半解像度、次に全解像度
    half = lambda z: cv2.resize(z, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    D = np.array([[2, 0, .5], [0, 2, .5], [0, 0, 1.0]])  # 半解像度 -> 全解像度（半画素ずれ込み）
    m = np.eye(2, 3, dtype=np.float32)
    crit = lambda n, e: (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, n, e)
    _, m = cv2.findTransformECC(half(a), half(b), m, cv2.MOTION_EUCLIDEAN, crit(50, 1e-5), half(mask), 3)
    F = D @ np.vstack([m, [0, 0, 1]]) @ np.linalg.inv(D)
    cc, m = cv2.findTransformECC(a, b, F[:2].astype(np.float32), cv2.MOTION_EUCLIDEAN, crit(iters, eps), mask, 3)
    return (M3 @ np.vstack([m, [0, 0, 1]]))[:2], float(cc)


def theta_of(M):
    return float(np.arctan2(M[1, 0], M[0, 0]))


def patch_shifts(ref, img, center, radius, size=96, step=96):
    """位置合わせ後に残る局所ずれ。[(cy, cx, dy, dx, response)]"""
    a, b = highpass(ref), highpass(img)
    win = cv2.createHanningWindow((size, size), cv2.CV_32F)
    out = []
    n = int(radius // step)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            y, x = center[0] + i * step, center[1] + j * step
            if np.hypot(i, j) * step + size * 0.71 > radius * 0.95:
                continue
            y0, x0 = int(y - size / 2), int(x - size / 2)
            p, q = a[y0:y0 + size, x0:x0 + size], b[y0:y0 + size, x0:x0 + size]
            (dx, dy), r = cv2.phaseCorrelate(p.copy(), q.copy(), win)
            out.append((y, x, dy, dx, r))
    return np.array(out)


def register_affine(ref, img, M0, ref_center, radius, iters=80, eps=1e-7):
    """剛体の結果 M0 からアフィンへ精密化（レンズ歪みによる見かけの拡縮に対応）。"""
    mask = (disk_mask(ref.shape, ref_center, radius * 0.97) * 255).astype(np.uint8)
    cc, m = cv2.findTransformECC(highpass(ref), highpass(img), np.asarray(M0, np.float32), cv2.MOTION_AFFINE,
                                 (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps), mask, 3)
    return m.astype(np.float64), float(cc)


def shift_field(shifts, shape, sigma=40.0, max_shift=3.0):
    """散在する局所ずれを、外れ値を除いて滑らかな変位場 (dy, dx) にする。"""
    y, x, dy, dx, r = shifts.T
    d2 = (y[:, None] - y) ** 2 + (x[:, None] - x) ** 2
    ok = np.hypot(dy, dx) < max_shift
    for i in range(len(y)):  # 近傍の中央値から外れた点を除外
        nb = np.argsort(d2[i])[1:9]
        if np.hypot(dy[i] - np.median(dy[nb]), dx[i] - np.median(dx[nb])) > 1.0:
            ok[i] = False
    s = 8
    gy, gx = np.mgrid[0:shape[0]:s, 0:shape[1]:s].astype(np.float64)
    n = np.zeros(gy.shape); a = np.zeros(gy.shape); b = np.zeros(gy.shape)
    for i in np.flatnonzero(ok):
        w = np.exp(-((gy - y[i]) ** 2 + (gx - x[i]) ** 2) / (2 * sigma ** 2)) + 1e-9
        n += w; a += w * dy[i]; b += w * dx[i]
    up = lambda z: cv2.warpAffine(z.astype(np.float32), np.array([[1 / s, 0, 0], [0, 1 / s, 0]]), shape[::-1],
                                  flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return up(a / n), up(b / n)


def warp_local(img, M, field, interp=cv2.INTER_LANCZOS4):
    """アフィンと局所変位を合成し、補間は 1 回だけ行う。"""
    h, w = field[0].shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x2, y2 = x + field[1], y + field[0]
    mx = (M[0, 0] * x2 + M[0, 1] * y2 + M[0, 2]).astype(np.float32)
    my = (M[1, 0] * x2 + M[1, 1] * y2 + M[1, 2]).astype(np.float32)
    return cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_REFLECT_101)
