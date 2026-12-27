"""V5c: アフィン + 局所補正。ずれは緑1で推定し、緑2で残差を測る（ノイズ独立の交差検証）。"""
import time
from concurrent.futures import ProcessPoolExecutor
from common import *
from syzyply.align import *

SIG = [30, 45, 70]


def split(c):
    """緑1だけ / 緑2だけの全解像度画像（各々 2px 格子から線形補間）。"""
    a = c.cfa.astype(np.float32) - c.black; out = []
    for oy, ox in ((0, 1), (1, 0)):
        out.append(cv2.warpAffine(a[oy::2, ox::2], np.array([[.5, 0, -ox / 2], [0, .5, -oy / 2]]), a.shape[::-1],
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
    return out


def run(job):
    n, M0, rp, rc = job
    ref = np.load(rp); g, c = load_green(n)
    M, cc = register_affine(ref, g, M0, rc, R)
    a, b = split(c)
    sa = patch_shifts(ref, warp(a, M), rc, R, 96, 48); sb0 = patch_shifts(ref, warp(b, M), rc, R)
    res = [np.sqrt((sb0[:, 2:4] ** 2).sum(1).mean())]
    for s in SIG:
        sb = patch_shifts(ref, warp_local(b, M, shift_field(sa, ref.shape, s)), rc, R)
        res.append(np.sqrt((sb[:, 2:4] ** 2).sum(1).mean()))
    full = patch_shifts(ref, warp(g, M), rc, R, 96, 48)  # 本番用は両方の緑で推定
    return M, cc, res, full


if __name__ == "__main__":
    t = time.time(); al = np.load(ROOT / "cache/align.npz"); rc = tuple(al["center"])
    with ProcessPoolExecutor(7) as ex:
        r = list(ex.map(run, [(n, M, str(ROOT / "cache/ref2.npy"), rc) for n, M in zip(NAMES, al["M"])]))
    e = np.array([x[2] for x in r]); g1 = np.arange(len(e)) < 23
    for k, l in enumerate(["affine only"] + [f"affine+local s={s}" for s in SIG]):
        print(f"{l:20s} med={np.median(e[:,k]):.3f} 95%={np.percentile(e[:,k],95):.3f} group1={np.median(e[g1,k]):.3f} group2={np.median(e[~g1,k]):.3f}")
    print("cc med", np.median([x[1] for x in r]), "scale%", np.round([100 * (np.sqrt(abs(np.linalg.det(x[0][:, :2]))) - 1) for x in r][::16], 2))
    np.savez(ROOT / "cache/align_affine.npz", names=NAMES, M=np.array([x[0] for x in r]), cc=[x[1] for x in r], shifts=np.array([x[3] for x in r]), center=rc, resid=e)
    print(f"{time.time()-t:.0f}s")
