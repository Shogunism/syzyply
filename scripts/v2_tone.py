"""V2: 階調・リニアリティ・ノイズ・デモザイク方式。"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, rawpy
from scipy.ndimage import uniform_filter
from syzyply.align import disk_mask
from syzyply.develop import rawpy_params
from syzyply.rawio import read_crop

ROOT = Path(__file__).resolve().parents[1]
frames = json.loads((ROOT / "reports/v1_frames.json").read_text())
WB = [2.45, 1.0, 1.29, 1.0]


def noise(name):
    """緑1の画素 - 周囲の緑2 4画素平均。分散は 1.25σ² + わずかな模様。"""
    c = read_crop(ROOT / f"cache/crops/{name}.npz")
    a = c.cfa.astype(np.float64) - c.black
    diag = (a[:-2, :-2] + a[:-2, 2:] + a[2:, :-2] + a[2:, 2:]) / 4
    G = np.zeros(a.shape, bool); G[0::2, 1::2] = G[1::2, 0::2] = True
    r = (a[1:-1, 1:-1] - diag); s = diag; g = G[1:-1, 1:-1]
    m = disk_mask(a.shape, c.center, c.radius * .93)[1:-1, 1:-1] & g
    sky = ~disk_mask(a.shape, c.center, c.radius * 1.1)[1:-1, 1:-1] & g
    out = [(float(s[sky].mean()), float(r[sky].var() / 1.25))]
    for lo in range(300, 1000, 100):
        k = m & (s >= lo) & (s < lo + 100)
        if k.sum() > 3000:
            q = np.percentile(r[k], [25, 75]); out.append((float(s[k].mean()), float(((q[1] - q[0]) / 1.349) ** 2 / 1.25)))
    return out


def dev(job):
    name, alg = job
    c = read_crop(ROOT / f"cache/crops/{name}.npz")
    t = time.time()
    with rawpy.imread(str(ROOT / f"data/raw/{name}.ARW")) as r:
        rgb = r.postprocess(**rawpy_params(WB, rawpy.DemosaicAlgorithm[alg]))
    sec = time.time() - t
    y, x = c.origin; n = c.cfa.shape[0]
    p = rgb[y:y + n, x:x + n].astype(np.float64)
    raw = c.cfa.astype(np.float64) - c.black
    G = np.zeros(raw.shape, bool); G[0::2, 1::2] = True
    k = G & (raw > 100)
    A = np.polyfit(raw[k], p[..., 1][k], 1); res = p[..., 1][k] - np.polyval(A, raw[k])
    return dict(name=name, alg=alg, sec=sec, shape=rgb.shape, slope=A[0], offset=A[1], resid=float(res.std()), max=float(p.max()))


if __name__ == "__main__":
    names = [f["name"] for f in frames if f["ok"]]
    with ProcessPoolExecutor(5) as ex:
        ns = list(ex.map(noise, names[::10]))
        jobs = [(n, "AHD") for n in names[::20]] + [(names[0], a) for a in ("LINEAR", "VNG", "PPG", "DCB", "DHT")]
        ds = list(ex.map(dev, jobs))
    pts = np.array([p for n in ns for p in n])
    b, a = np.polyfit(pts[:, 0], pts[:, 1], 1)
    print(f"noise var = {b:.4f}*DN + {a:.2f}  gain={1/b:.2f} e-/DN  read={np.sqrt(max(a,0)):.2f} DN")
    for lo in range(0, 1000, 100):
        k = (pts[:, 0] >= lo) & (pts[:, 0] < lo + 100)
        if k.any(): print(f"  signal~{pts[k,0].mean():6.1f} sigma={np.sqrt(pts[k,1].mean()):.2f} SNR={pts[k,0].mean()/np.sqrt(pts[k,1].mean()):.1f}")
    for d in ds: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    # 階調の刻み
    v = np.concatenate([read_crop(ROOT / f"cache/crops/{n}.npz").cfa[0::2, 1::2].ravel() for n in names[::20]])
    u = np.unique(v)
    for lo in (520, 700, 900, 1100, 1300, 1500):
        w = u[(u >= lo) & (u < lo + 100)]; print("DN", lo, "step", np.unique(np.diff(w), return_counts=True))
    gmax = np.array([f["g_max"] for f in frames if f["ok"]])
    print("peak/saturation", gmax.max() / (16383 - 512), "stops headroom", np.log2((16383 - 512) / gmax.max()))
    (ROOT / "reports/v2_noise.json").write_text(json.dumps(dict(slope=b, read_var=max(a, 0), points=pts.tolist(), develop=ds), indent=1))
