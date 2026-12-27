"""V5: 位置合わせ精度。合成（正解あり）と実写（局所残差）。"""
import time
from concurrent.futures import ProcessPoolExecutor
from common import *
from syzyply.align import patch_shifts, register, theta_of, warp, rigid
from syzyply.synth import make_frame

REF = "DSC04040"


def reg(job):
    name, refpath, rc = job
    t = time.time(); ref = np.load(refpath); g, c = load_green(name)
    M, cc = register(ref, g, rc, c.center, R)
    sec = time.time() - t
    ps = patch_shifts(ref, warp(g, M), rc, R)
    return name, M, cc, sec, ps


def stack(job):
    names, Ms = job
    acc = 0
    for n, M in zip(names, Ms):
        g, _ = load_green(n); w = warp(g, M); acc = acc + w * (700 / np.median(w[w > 200]))
    return acc


def syn(job):
    i, refpath, rc = job
    truth = np.load(refpath); rng = np.random.default_rng(i)
    th, dy, dx = rng.uniform(-.015, .015), *rng.uniform(-3, 3, 2)
    cfa, M = make_frame(truth, rc, rng, th, dy, dx, blur=(rng.uniform(0, .8), rng.uniform(0, .8), rng.uniform(0, 3.14)))
    est, cc = register(truth, green_linear(cfa), rc, (rc[0] + dy + rng.normal(0, .5), rc[1] + dx + rng.normal(0, .5)), R)
    a = np.linspace(0, 6.28, 24); P = np.c_[rc[1] + R * .8 * np.cos(a), rc[0] + R * .8 * np.sin(a), np.ones(24)]
    e = P @ est.T - P @ M.T
    return np.hypot(*e.T).max(), np.hypot(*e.mean(0)), abs(theta_of(est) - th)


if __name__ == "__main__":
    t = time.time(); (ROOT / "cache").mkdir(exist_ok=True)
    g, c = load_green(REF); rc = tuple(float(v) for v in c.center)
    p = str(ROOT / "cache/ref0.npy"); np.save(p, g)
    with ProcessPoolExecutor(7) as ex:
        for it in range(2):  # 1枚基準 -> スタック基準
            res = list(ex.map(reg, [(n, p, rc) for n in NAMES]))
            Ms = [r[1] for r in res]
            acc = sum(ex.map(stack, [(NAMES[i::7], Ms[i::7]) for i in range(7)])) / len(NAMES)
            p = str(ROOT / f"cache/ref{it+1}.npy"); np.save(p, acc.astype(np.float32))
            print(f"pass{it} {time.time()-t:.0f}s cc min/med {min(r[2] for r in res):.4f}/{np.median([r[2] for r in res]):.4f} sec/frame {np.mean([r[3] for r in res]):.2f}")
        # 最終基準に対する残差は、直前の基準(ref1)に対して測定済み
        s = np.array(list(ex.map(syn, [(i, str(ROOT / "cache/ref2.npy"), rc) for i in range(42)])))
    np.savez(ROOT / "cache/align.npz", names=NAMES, M=np.array(Ms), cc=[r[2] for r in res], center=rc)
    print("synthetic: max-over-disk err med/95%%/max %.4f %.4f %.4f px, rot err max %.5f deg" % (np.median(s[:, 0]), np.percentile(s[:, 0], 95), s[:, 0].max(), np.degrees(s[:, 2].max())))
    th = np.degrees([theta_of(M) for M in Ms]); print("rotation deg first/last/range", th[0], th[-1], np.ptp(th))
    d = np.array([r[4][:, 2:4] for r in res])  # frame, patch, (dy,dx)
    print("patches", d.shape, "resp", np.median([r[4][:, 4] for r in res]))
    fr = np.sqrt((d ** 2).sum(2)); bias = d.mean(0)
    print("real residual per patch rms med/95/max-frame %.3f %.3f %.3f px; static bias rms %.3f" % (np.median(np.sqrt((fr**2).mean(1))), np.percentile(np.sqrt((fr**2).mean(1)), 95), np.sqrt((fr**2).mean(1)).max(), np.sqrt((bias**2).sum(1).mean())))
    print("frame-mean shift (global error) rms %.3f px" % np.sqrt((d.mean(1) ** 2).sum(1).mean()))
    np.savez(ROOT / "cache/residual.npz", d=d, yx=res[0][4][:, :2])
    print("worst", [NAMES[i] for i in np.argsort(-np.sqrt((fr**2).mean(1)))[:5]], f"total {time.time()-t:.0f}s")
