import cv2, numpy as np
from syzyply.align import disk_mask, patch_shifts, register, shift_field, warp_local
from syzyply.develop import green_linear
from syzyply.metrics import evaluate, noise_gain
from syzyply.synth import blur_amount, blur_kernel, make_frame

C, RAD = (256.0, 256.0), 200.0


def moon(seed=1):
    r = np.random.default_rng(seed).normal(0, 1, (512, 512)).astype(np.float32)
    t = sum(cv2.GaussianBlur(r, (0, 0), s) * s * 90 for s in (1.2, 3, 8))
    return np.where(disk_mask(t.shape, C, RAD), np.clip(700 + t, 200, 1500), 2).astype(np.float32)


def test_register_recovers_known_rigid_motion():
    t = moon(); cfa, M = make_frame(t, C, np.random.default_rng(2), 0.01, 1.3, -2.4)
    est, _ = register(t, green_linear(cfa), C, (C[0] + 1, C[1] - 2), RAD)
    p = np.array([[256, 100, 1], [400, 256, 1], [256, 400, 1.0]])
    assert np.abs(p @ est.T - p @ M.T).max() < 0.1


def test_noise_correction_removes_noise_bias():
    t = moon(); m = disk_mask(t.shape, C, 170); G = noise_gain()
    clean = evaluate(green_linear(t), m)
    n = np.random.default_rng(3).normal(0, 20, t.shape).astype(np.float32); noisy = green_linear(t + n)
    raw, cor = evaluate(noisy, m), evaluate(noisy, m, 400.0, G)
    for k in G:
        assert abs(cor[k] - clean[k]) < 0.25 * abs(raw[k] - clean[k])


def test_local_field_reduces_smooth_distortion():
    t = moon(); y, x = np.mgrid[:512, :512].astype(np.float32); I = np.array([[1, 0, 0], [0, 1, 0.0]])
    d = warp_local(t, I, (0.6 * np.sin(x / 80), 0.6 * np.cos(y / 80)))
    f = shift_field(patch_shifts(t, d, C, RAD, 96, 32), t.shape, 30.0)
    rms = lambda a: np.sqrt((patch_shifts(t, a, C, RAD, 96, 48)[:, 2:4] ** 2).sum(1).mean())
    assert rms(warp_local(d, I, f)) < 0.5 * rms(d)


def test_blur_kernel_small_sigma_is_accurate():
    # 画素で積分した sigma=0.3 の分散は 2軸 x P(|x|>0.5)
    from math import erfc, sqrt
    assert abs(blur_amount(blur_kernel(.3, .3, 0)) - 2 * erfc(.5 / (.3 * sqrt(2)))) < 0.01


def test_register_handles_any_rotation_and_position():
    t = moon()
    for i, deg in enumerate((-170, -90, -12, 4.2, 45, 133)):
        cfa, M = make_frame(t, C, np.random.default_rng(i), np.radians(deg), 2.3 - i, 1.7 * i - 4)
        est, _ = register(t, green_linear(cfa), C, (C[0] + 2.3 - i + .4, C[1] + 1.7 * i - 4 - .4), RAD)
        p = np.array([[256, 100, 1], [400, 256, 1], [256, 400, 1.0]])
        assert np.abs(p @ est.T - p @ M.T).max() < 0.1, deg


def test_cli_survives_non_japanese_stdout():
    import os, subprocess, sys
    from pathlib import Path
    r = subprocess.run([sys.executable, "-m", "syzyply", "--help"], cwd=Path(__file__).resolve().parents[1], capture_output=True, env={**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"})
    assert r.returncode == 0, r.stderr
