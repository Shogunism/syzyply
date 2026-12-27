"""V1: 全枚を読み込み、月を切り出してキャッシュする。"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from syzyply.rawio import green_half, load_crop, read_crop, read_exif, save_crop

ROOT = Path(__file__).resolve().parents[1]


def one(p):
    t = time.time()
    try:
        out = ROOT / "cache/crops" / (p.stem + ".npz")
        if not out.exists():
            save_crop(out, load_crop(p))
        c = read_crop(out)
        g1, g2 = green_half(c.cfa.astype(np.float32) - c.black)
        m = g1 > 200
        return dict(name=p.stem, ok=True, origin=[int(v) for v in c.origin], center=[float(v) for v in c.center],
                    radius=c.radius, black=c.black, white=c.white, g_median=float(np.median(g1[m])),
                    g_max=float(max(g1.max(), g2.max())), sky=float(g1[:60, :60].mean()),
                    levels=int(len(np.unique(c.cfa))), sec=time.time() - t, exif=read_exif(p))
    except Exception as e:
        return dict(name=p.stem, ok=False, error=repr(e))


if __name__ == "__main__":
    (ROOT / "cache/crops").mkdir(parents=True, exist_ok=True)
    t = time.time()
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(one, sorted((ROOT / "data/raw").glob("*.ARW"))))
    ok = [r for r in rows if r["ok"]]
    (ROOT / "reports/v1_frames.json").write_text(json.dumps(rows, indent=1))
    print(f"n={len(rows)} ok={len(ok)} wall={time.time()-t:.1f}s per-frame={np.mean([r['sec'] for r in ok]):.2f}s")
    print([r for r in rows if not r["ok"]])
    for k in ("radius", "g_median", "g_max", "sky", "black", "white", "levels"):
        a = np.array([r[k] for r in ok]); print(f"{k:9s} min={a.min():.3f} med={np.median(a):.3f} max={a.max():.3f} cv%={100*a.std()/max(abs(a.mean()),1e-9):.3f}")
    print(ok[0]["exif"])
