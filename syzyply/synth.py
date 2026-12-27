"""正解の分かっている合成フレーム（ずれ・ぼけ・ノイズ）を作る。"""
import cv2
import numpy as np
from .align import rigid, warp


def blur_kernel(a, b, ang, n=8, os=9):
    """画素内を os 倍で細分して積分したガウスぼけ。小さな sigma でも正しい量になる。"""
    q = (np.arange((2 * n + 1) * os) - ((2 * n + 1) * os - 1) / 2) / os
    y, x = np.meshgrid(q, q, indexing="ij")
    u, v = x * np.cos(ang) + y * np.sin(ang), -x * np.sin(ang) + y * np.cos(ang)
    k = np.exp(-u ** 2 / (2 * max(a, .08) ** 2) - v ** 2 / (2 * max(b, .08) ** 2))
    k = k.reshape(2 * n + 1, os, 2 * n + 1, os).sum((1, 3))
    return (k / k.sum()).astype(np.float32)


def blur_amount(k):
    """実際に適用したカーネルの分散（= 正解のぼけ量）。"""
    n = k.shape[0] // 2; y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return float((k * (x ** 2 + y ** 2)).sum())


def make_frame(truth, center, rng, theta=0.0, dy=0.0, dx=0.0, blur=(0.0, 0.0, 0.0), gain_var=0.655, read_var=6.0, noise=1.0, scale=1.0):
    """truth: リニアの緑[DN]。blur=(sigma_major, sigma_minor, angle)。戻り値は黒レベル0のCFA(緑のみ有効)。"""
    a, b, ang = blur
    img = truth.astype(np.float32)
    if max(a, b) > 0:
        img = cv2.filter2D(img, -1, blur_kernel(a, b, ang))
    # truth 座標 -> フレーム座標が rigid(theta,dy,dx)。逆に引いて生成する
    M = rigid(theta, dy, dx, center)
    img = warp(img, cv2.invertAffineTransform(M)) * scale
    s = np.sqrt(np.maximum(img, 0) * gain_var + read_var) * noise
    return img + rng.normal(0, 1, img.shape).astype(np.float32) * s, M
