"""色ごとの合成。線形補間されたフレームを使う方式と、生画素を直接積む方式。"""
import cv2
import numpy as np
from .develop import green_linear

SITES = {0: [(0, 0)], 1: [(0, 1), (1, 0)], 2: [(1, 1)]}  # RGGB


def plane_full(cfa, oy, ox):
    """ベイヤーの 1 平面を全解像度へ線形補間。"""
    return cv2.warpAffine(cfa[oy::2, ox::2], np.array([[.5, 0, -ox / 2], [0, .5, -oy / 2]]), cfa.shape[::-1],
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def channel_linear(cfa, ch):
    return green_linear(cfa) if ch == 1 else plane_full(cfa, *SITES[ch][0])


def sample_maps(M, field, shape, scale=1.0):
    """出力画素 -> フレーム座標。局所変位とアフィンを合成し、補間を 1 回で済ませる。"""
    h, w = int(round(shape[0] * scale)), int(round(shape[1] * scale))
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x, y = (x + .5) / scale - .5, (y + .5) / scale - .5
    if field is not None:
        dy, dx = field if scale == 1 else (cv2.remap(f, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for f in field)
        x, y = x + dx, y + dy
    return ((M[0, 0] * x + M[0, 1] * y + M[0, 2]).astype(np.float32), (M[1, 0] * x + M[1, 1] * y + M[1, 2]).astype(np.float32))


def frame_contribution(cfa, ch, M, field, method, scale=1.0, interp=cv2.INTER_LANCZOS4):
    """(値x重み, 重み) を返す。cfa 方式では実在する画素だけが寄与する。"""
    mx, my = sample_maps(M, field, cfa.shape, scale)
    if method == "linear":
        v = cv2.remap(channel_linear(cfa, ch), mx, my, interp, borderMode=cv2.BORDER_REFLECT_101)
        return v, np.ones_like(v)
    m = np.zeros(cfa.shape, np.float32)
    for oy, ox in SITES[ch]:
        m[oy::2, ox::2] = 1
    rm = lambda z: cv2.remap(z, mx, my, interp, borderMode=cv2.BORDER_REFLECT_101)
    return rm(cfa * m), rm(m)


def robust_combine(cube, mode, k=3.0):
    """cube: (frame, ...)。sigma は中央値と MAD を基準に外れ値を除いた平均。"""
    med = np.median(cube, 0)
    if mode == "median":
        return med
    s = 1.4826 * np.median(np.abs(cube - med), 0) + 1e-6
    ok = np.abs(cube - med) <= k * s
    return (cube * ok).sum(0) / np.maximum(ok.sum(0), 1)
