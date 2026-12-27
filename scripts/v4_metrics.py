"""V3/V4: 指標の速度と有効性。"""
import time
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import spearmanr
from common import *
from syzyply.align import disk_mask, warp_local, shift_field
from syzyply.metrics import REGISTRY, evaluate, limb_width, noise_gain
from syzyply.synth import blur_amount, blur_kernel, make_frame
from v5c_local import split
G = noise_gain(); KEYS = list(REGISTRY)
bp = lambda z: cv2.GaussianBlur(z, (0, 0), .7) - cv2.GaussianBlur(z, (0, 0), 1.6)


def score(g, center, corr=True, nf=1.0):
    m = disk_mask(g.shape, center, R * .9); s = 700 / g[m].mean()
    nv = (GAIN_VAR * g[m].mean() + READ_VAR) * s * s * nf if corr else 0
    return evaluate(g * s, m, nv, G)


def real(i):
    al = np.load(ROOT / "cache/align_affine.npz"); rc = al["center"]; ref = np.load(ROOT / "cache/ref_sharp.npy")
    g, c = load_green(NAMES[i]); t = time.time(); s = score(g, c.center); sec = time.time() - t
    a, b = split(c); sa, sb = score(a, c.center, False), score(b, c.center, False)
    # 基準スタックへの帯域伝達率（ノイズは基準と無相関なので偏らない）。緑2だけで測る
    w = warp_local(b, al["M"][i], shift_field(al["shifts"][i], g.shape, 30.0)); m = disk_mask(g.shape, rc, R * .85)
    w = w * 700 / w[m].mean(); T = (bp(w)[m] * bp(ref)[m]).sum() / (bp(ref)[m] ** 2).sum()
    lw = np.nanmedian(limb_width(cv2.GaussianBlur(g, (0, 0), .5), c.center, c.radius))
    return [s[k] for k in KEYS], [sa[k] for k in KEYS], [sb[k] for k in KEYS], T, lw, sec


def syn(j):
    i, noisy = j; rng = np.random.default_rng(1000 + i); t = np.load(ROOT / "cache/ref_sharp.npy"); rc = np.load(ROOT / "cache/align_affine.npz")["center"]
    a, b = rng.uniform(0, .9, 2); an = rng.uniform(0, 3.14); nz = rng.uniform(.8, 1.6) if noisy else 1.0
    cfa, _ = make_frame(t, rc, rng, rng.uniform(-.01, .01), *rng.uniform(-1, 1, 2), blur=(a, b, an), noise=nz, scale=rng.uniform(.85, 1.1))
    g = green_linear(cfa); u = score(g, rc, False); v = score(g, rc, True, nz ** 2)
    return -blur_amount(blur_kernel(a, b, an)), [u[k] for k in KEYS], [v[k] for k in KEYS]


if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(7) as ex:
        rr = list(ex.map(real, range(len(NAMES)), chunksize=4)); s0 = list(ex.map(syn, [(i, False) for i in range(70)])); s1 = list(ex.map(syn, [(i, True) for i in range(70)]))
    S, A, B = (np.array([r[k] for r in rr]) for k in range(3)); T = np.array([r[3] for r in rr]); lw = np.array([r[4] for r in rr])
    rho = lambda a, b: spearmanr(a, b)[0]
    q0, q1 = np.array([x[0] for x in s0]), np.array([x[0] for x in s1]); g2 = slice(23, None)
    print(f"all metrics sec/frame {np.mean([r[5] for r in rr]):.2f}")
    print("metric        | synth raw/corr | synth+noise raw / corrected | reject blurred23 | sharp107: vs transfer(G2) vs limb  repeat(G1,G2) CV%")
    for k, n in enumerate(KEYS):
        rej = np.isin(np.argsort(S[:, k])[:23], np.arange(23)).sum()
        print(f"{n:13s} | {rho(np.array([x[1] for x in s0])[:,k],q0):.3f} / {rho(np.array([x[2] for x in s0])[:,k],q0):.3f} | {rho(np.array([x[1] for x in s1])[:,k],q1):.3f} / {rho(np.array([x[2] for x in s1])[:,k],q1):.3f} | {rej}/23 | {rho(A[g2,k],T[g2]):.3f}  {rho(S[g2,k],-lw[g2]):.3f}  {rho(A[g2,k],B[g2,k]):.3f}  {100*S[g2,k].std()/abs(S[g2,k].mean()):.2f}")
    print("transfer vs limb (sharp107)", rho(T[g2], -lw[g2]), "transfer range", np.percentile(T[g2], [0, 10, 50, 90, 100]).round(3), "blurred", np.median(T[:23]).round(3))
    print("limb width sharp/blurred", np.median(lw[g2]), np.median(lw[:23]))
    np.savez(ROOT / "cache/scores.npz", S=S, A=A, B=B, T=T, lw=lw, keys=KEYS); print(f"{time.time()-t:.0f}s")
