"""V5b: 実写残差を 平行移動/スケール/アフィン/局所/測定ノイズ に分解する。"""
from concurrent.futures import ProcessPoolExecutor
from common import *
from syzyply.align import patch_shifts, warp
from syzyply.synth import make_frame


def floor(i):
    """同一画像+実測ノイズだけの場合の局所ずれ測定誤差。"""
    t = np.load(ROOT / "cache/ref2.npy"); rc = np.load(ROOT / "cache/align.npz")["center"]
    cfa, _ = make_frame(t, rc, np.random.default_rng(i), dy=.3, dx=.4)
    M = np.array([[1, 0, .4], [0, 1, .3]])
    return patch_shifts(t, warp(green_linear(cfa), M), rc, R)[:, 2:4]


if __name__ == "__main__":
    z = np.load(ROOT / "cache/residual.npz"); d, yx = z["d"], z["yx"]
    al = np.load(ROOT / "cache/align.npz"); rc = al["center"]
    with ProcessPoolExecutor(7) as ex: fl = np.array(list(ex.map(floor, range(7))))
    rms = lambda a: np.sqrt((a ** 2).sum(-1).mean(-1))
    print("patch noise floor rms", rms(fl).mean())
    u = (yx - rc) / R
    A1 = np.c_[np.ones(len(u)), u]
    out = {"raw": d}
    S = np.zeros((2 * len(u), 4)); S[0::2, 0] = 1; S[1::2, 1] = 1; S[0::2, 2] = u[:, 0]; S[1::2, 2] = u[:, 1]; S[0::2, 3] = u[:, 1]; S[1::2, 3] = -u[:, 0]
    q = d.reshape(len(d), -1); cs = np.linalg.lstsq(S, q.T, rcond=None)[0]
    out["similarity"] = (q.T - S @ cs).T.reshape(d.shape)
    ca = np.linalg.lstsq(A1, d.transpose(1, 0, 2).reshape(len(u), -1), rcond=None)[0]
    out["affine"] = (d.transpose(1, 0, 2).reshape(len(u), -1) - A1 @ ca).reshape(len(u), len(d), 2).transpose(1, 0, 2)
    A2 = np.c_[A1, u[:, :1] ** 2, u[:, 1:] ** 2, u[:, :1] * u[:, 1:]]
    cq = np.linalg.lstsq(A2, d.transpose(1, 0, 2).reshape(len(u), -1), rcond=None)[0]
    out["quadratic"] = (d.transpose(1, 0, 2).reshape(len(u), -1) - A2 @ cq).reshape(len(u), len(d), 2).transpose(1, 0, 2)
    g1 = np.arange(len(d)) < 23
    for k, v in out.items():
        r = rms(v); print(f"{k:11s} all med={np.median(r):.3f} 95%={np.percentile(r,95):.3f} | group1 med={np.median(r[g1]):.3f} group2 med={np.median(r[~g1]):.3f}")
    sc = cs[2]; print("limb displacement by scale[px]: every 8th", np.round(sc[::8], 2))
    print("radius from limb          : every 8th", np.round([f["radius"] for f in FRAMES][::8], 2))
    print("corr(scale, limb radius)", np.corrcoef(sc, [f["radius"] for f in FRAMES])[0, 1])
    a = ca.reshape(3, len(d), 2)  # y,x の係数
    print("affine medians dyy,dyx,dxy,dxx group2:", np.round(np.median(a[1:, ~g1], axis=1).ravel(), 3), "std", np.round(a[1:, ~g1].std(1).ravel(), 3))
    print("median-over-patch max outliers", (np.hypot(*out["affine"].transpose(2, 0, 1)) > 2).mean(), "cc by frame group1/2", np.median(al["cc"][g1]), np.median(al["cc"][~g1]))
