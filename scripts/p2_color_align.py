"""赤・青の位置合わせ（全解像度ECC。半解像度ECCは誤差が約5倍で不採用）の誤差を、正解のある合成フレームで測る。"""
import glob
from concurrent.futures import ProcessPoolExecutor
from common import *
from syzyply.align import *
from syzyply.stack import plane_full, SITES
from syzyply.synth import make_frame
def one(i):
    t = np.load(ROOT / "cache/ref_sharp.npy"); rc = tuple(np.load(ROOT / "cache/align_affine.npz")["center"]); rng = np.random.default_rng(i)
    dy, dx = rng.uniform(-3, 3, 2); th = rng.uniform(-.01, .01); cfa, M = make_frame(t, rc, rng, th, dy, dx, blur=(.5, .5, 0), scale=.55)
    M0 = M.copy(); M0[:, 2] += rng.normal(0, .4, 2); a = np.linspace(0, 6.28, 16); P = np.c_[rc[1] + R * .8 * np.cos(a), rc[0] + R * .8 * np.sin(a), np.ones(16)]; o = []
    for ch in (0, 2):
        z = plane_full(cfa, *SITES[ch][0])
        for f in (lambda: register_affine(t, z, M0, rc, R, 40, 1e-6)):
            e = P @ (f()[0] - M).T; o += [np.hypot(*e.T).max(), *e.mean(0)]
    return o
if __name__ == "__main__":
    with ProcessPoolExecutor(7) as ex: r = np.array(list(ex.map(one, range(21))))
    for j, n in enumerate(("R", "B")): print(n, "max-err med %.3f worst %.3f  mean bias (x,y) %s" % (np.median(r[:, 3*j]), r[:, 3*j].max(), r[:, 3*j+1:3*j+3].mean(0).round(4)))
