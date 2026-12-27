"""仕上げ: SNR に基づくウィーナー型デコンボリューション、色変換、書き出し。"""
import cv2
import numpy as np
import tifffile
from PIL import ImageCms
from .metrics import limb_width


def mtf(shape, scale, fnumber, sigma, pixel_um=5.12, wavelength_um=0.55):
    """回折 x 画素開口 x ガウス（大気・位置合わせの残り）。周波数は元画素あたり。"""
    fy, fx = np.fft.fftfreq(shape[0])[:, None] * scale, np.fft.rfftfreq(shape[1])[None] * scale
    f = np.hypot(fy, fx)
    v = np.clip(f * wavelength_um * fnumber / pixel_um, 0, 1)
    dif = 2 / np.pi * (np.arccos(v) - v * np.sqrt(1 - v * v))
    return dif * np.abs(np.sinc(fx) * np.sinc(fy)) * np.exp(-2 * (np.pi * sigma * f) ** 2), f


def estimate_sigma(lum, center, radius, scale, fnumber, pixel_um):
    """縁の幅から回折と画素の寄与を引いた残りのぼけ。月の地形で広がるため上限寄りの推定。"""
    tot = np.nanmedian(limb_width(lum.astype(np.float32), center, radius)) / 2.355 / scale
    dif = 0.42 * 0.55 * fnumber / pixel_um
    return float(np.sqrt(max(tot ** 2 - dif ** 2 - 1 / 12, 0.05)))


def limb_distance(lum, center, radius):
    """縁からの内向き距離[px]。縁は真円とみなさず、方位ごとの半値位置を実測して使う。"""
    n = 720; th = np.arange(n) * 2 * np.pi / n; rr = np.arange(-15, 15, .25)
    P = cv2.remap(lum.astype(np.float32), (center[1] + (radius + rr)[:, None] * np.cos(th)).astype(np.float32),
                  (center[0] + (radius + rr)[:, None] * np.sin(th)).astype(np.float32), cv2.INTER_LINEAR)
    half = .5 * np.median(P[:28], 0)
    e = np.array([rr[np.flatnonzero(P[:, j] > half[j])[-1]] if (P[:, j] > half[j]).any() else 0 for j in range(n)])
    # 近傍で最も内側寄りの縁を採り、地形の凹みでも円盤の外を拾わないようにする
    k = 6; ext = np.concatenate([e[-3 * k:], e, e[:3 * k]])
    lo = np.array([np.percentile(ext[i + 2 * k:i + 4 * k + 1], 20) for i in range(n)])
    lo = np.convolve(np.concatenate([lo[-k:], lo, lo[:k]]), np.ones(2 * k + 1) / (2 * k + 1), "valid")
    y, x = np.mgrid[:lum.shape[0], :lum.shape[1]].astype(np.float32); dy, dx = y - center[0], x - center[1]
    r = np.hypot(dy, dx) + 1e-6; edge = radius + np.interp(np.arctan2(dy, dx) % (2 * np.pi), np.append(th, 2 * np.pi), np.append(lo, lo[0]))
    return (edge - r).astype(np.float32), r, dy, dx


def fill_outside(img, center, dist, inset=4.0):
    """縁のすぐ内側で折り返して円盤の外を埋める。縁の段差による偽の輪郭（リンギング）を防ぐ。"""
    d, r, dy, dx = dist
    rr = np.where(d < inset, np.maximum(r + 2 * (d - inset), 0), r)
    out = cv2.remap(img, (center[1] + dx * rr / r).astype(np.float32), (center[0] + dy * rr / r).astype(np.float32), cv2.INTER_CUBIC)
    return np.where(d < inset, out, img).astype(np.float32)


def wiener(lum, half_a, half_b, center, radius, scale, fnumber, sigma, pixel_um, max_gain):
    """半分ずつの 2 スタックの一致度から周波数ごとの SNR を実測し、信用できる帯域だけ復元する。"""
    dist = limb_distance(lum, center, radius)
    fa, fb, img = (fill_outside(h, center, dist, 4.0 * scale) for h in (half_a, half_b, lum))
    win = np.outer(np.hanning(lum.shape[0]), np.hanning(lum.shape[1])).astype(np.float32)
    A, B = (np.fft.rfft2((h - h.mean()) * win) for h in (fa, fb))
    H, f = mtf(lum.shape, scale, fnumber, sigma, pixel_um)
    nb = 200; idx = np.minimum((f / f.max() * nb).astype(int), nb - 1).ravel()
    avg = lambda z: np.bincount(idx, z.ravel(), nb) / np.maximum(np.bincount(idx, minlength=nb), 1)
    S, N = np.maximum(avg((A * B.conj()).real), 0), avg(np.abs(A - B) ** 2) / 4
    snr = np.convolve(np.pad(S / np.maximum(N, 1e-12), 2, "edge"), np.ones(5) / 5, "valid")
    # SNR が 1 を割った先は信号とみなさない（単調に減らし、再上昇を許さない）
    wp = np.minimum.accumulate(snr / (1 + snr)) * np.clip(2 * np.minimum.accumulate(snr), 0, 1)
    w = wp[idx].reshape(f.shape)
    g = np.minimum(1 / np.maximum(H, 1e-3), max_gain) * w
    g[f < 0.01] = 1
    # 周波数の低い側は変えず、復元の打ち切りは滑らかに
    P = 64; pad = np.pad(img, P, mode="reflect")
    H2, f2 = mtf(pad.shape, scale, fnumber, sigma, pixel_um)
    prof = np.bincount(idx, g.ravel(), nb) / np.maximum(np.bincount(idx, minlength=nb), 1)
    g2 = np.interp(f2, (np.arange(nb) + .5) / nb * f.max(), prof)
    out = np.fft.irfft2(np.fft.rfft2(pad) * g2, pad.shape)[P:-P, P:-P].astype(np.float32)
    # 縁の数 px は未処理の画像へ滑らかに戻す
    t = np.clip((dist[0] / scale - 3.0) / 8.0, 0, 1); t = t * t * (3 - 2 * t)
    # 近傍の明暗の範囲から大きくはみ出す分を抑え、影のつぶれや縁取りを防ぐ
    k = np.ones((5, 5), np.uint8); base = np.maximum(lum, 1)
    lo, hi = cv2.erode(base, k), cv2.dilate(base, k); room = .6 * (hi - lo) + .04 * base
    out = np.clip(out, lo - room, hi + room)
    return lum * (1 - t) + out * t, dict(freq=((np.arange(nb) + .5) / nb * f.max()).tolist(), snr=snr.tolist(), gain=prof.tolist())


def cam_to_srgb(xyz_to_cam):
    """LibRaw の行列（XYZ->カメラ）から、白が白に写るカメラ->sRGB 行列を作る。"""
    srgb_to_xyz = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
    c = np.asarray(xyz_to_cam)[:3] @ srgb_to_xyz
    return np.linalg.inv(c / c.sum(1, keepdims=True))


def srgb_encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)


def to16(x):
    return np.round(np.clip(x, 0, 1) * 65535).astype(np.uint16)


def write_tiff(path, rgb16, srgb, meta):
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes() if srgb else None
    tifffile.imwrite(path, rgb16, photometric="rgb", iccprofile=icc, description=meta, compression="zlib")


def write_png(path, rgb16):
    ok, buf = cv2.imencode(".png", rgb16[..., ::-1])  # OpenCV は 16bit PNG を保持する
    if not ok: raise IOError(path)
    buf.tofile(str(path))


def write_dng(path, cam, white, xyz_to_cam, neutral, model, meta, make="SONY"):
    """色変換とホワイトバランスの前の画像を、16bit のリニア DNG（デモザイク済みの RAW）で書く。cam は H x W x 3。"""
    black, top = 1024, 65535  # 黒を浮かせ、0 付近のノイズの負の側を残す
    peak = max(float(cam.max()), white * .25)  # 一番明るい画素も白飛びさせず、差は BaselineExposure で戻す
    v = np.round(np.clip(cam / peak * (top - black) + black, 0, top)).astype(np.uint16)
    rat = lambda a, d: [int(q) for x in np.ravel(a) for q in (round(float(x) * d), d)]
    n = np.asarray(neutral, float); n = n / n.max(); name = (f"Sony {model}" if make == "SONY" else model) if model else "Syzyply"
    tags = [(50706, 1, 4, bytes([1, 4, 0, 0]), True), (50707, 1, 4, bytes([1, 1, 0, 0]), True), (50708, 2, None, name, True),
            (50714, 3, 3, [black] * 3, True), (50717, 3, 3, [top] * 3, True),
            (50721, 10, 9, rat(np.asarray(xyz_to_cam)[:3], 10000), True), (50778, 3, 1, 21, True),  # 21 = D65
            (50728, 5, 3, rat(n, 1000000), True), (50730, 10, 1, rat(np.log2(peak / white), 10000), True), (274, 3, 1, 1, True)]
    if model: tags += [(271, 2, None, make, True), (272, 2, None, model, True)]
    tifffile.imwrite(path, v, photometric=34892, planarconfig="contig", byteorder="<", software="Syzyply", description=meta, metadata=None, extratags=tags)
