"""28枚版を基準に、撮影機会をまたいだ合成で品質が落ちるかを判定する。

位置合わせ: 緑1で局所ずれを推定し、緑2で残差を測る（ノイズ独立）。
合成: 交互に分けた2つの半スタックの相互スペクトルから、細部の振幅とSNRを測る。
"""
import glob
from concurrent.futures import ProcessPoolExecutor
from common import *
from syzyply import align as al
from syzyply.config import Config
from syzyply.pipeline import _init, rank, stack_frames
from syzyply.rawio import read_crop
from syzyply.stack import plane_full
C = ROOT / "cache/all"
num = lambda n: int(n[3:8])
def group(n): k = num(n); return "A:3891-3918" if k < 3919 else "B:3919-3970" if k < 3971 else "C:3971-3993" if k < 3994 else "D:3994-4104"
def load():
    rows = [json.loads(p.read_text(encoding="utf8")) for p in C.glob("*.json")]; rows = rank(rows, Config())
    z = np.load(C / "last_align.npz"); a = {}
    for n in z["names"]:
        for f in C.glob(f"{n}.*.npz"):
            with np.load(f) as d:
                if "shifts" in d.files: a[str(n)] = {k: d[k] for k in d.files}
    return rows, a, str(z["ref"]), tuple(z["center"]), float(z["radius"])
def resid(j):
    r, a, ref, rc, rad = j; ref = np.load(ref); c = read_crop(r["crop"]); f = c.cfa.astype(np.float32) - c.black; g1, g2 = plane_full(f, 0, 1), plane_full(f, 1, 0)
    s = al.patch_shifts(ref, al.warp(g1, a["M"]), rc, rad, 96, 48); e = [al.warp(g2, a["M"]), al.warp_local(g2, a["M"], al.shift_field(s, ref.shape, 30.0))]
    return r["name"], [float(np.sqrt((al.patch_shifts(ref, z, rc, rad)[:, 2:4] ** 2).sum(1).mean())) for z in e]
BANDS = ((1/10, 1/6), (1/6, 1/4), (1/4, 1/3))
def spec(A, B, rc):
    n = 800; y, x = int(rc[0]) - 400, int(rc[1]) - 400; w = np.outer(np.hanning(n), np.hanning(n)); f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None])
    a, b = (np.fft.rfft2((z[1][y:y + n, x:x + n] - 700) * w) for z in (A, B)); o = []
    for lo, hi in BANDS: m = (f >= lo) & (f < hi); S = (a[m] * b[m].conj()).real.mean(); o.append((np.sqrt(S), np.sqrt(S / ((abs(a[m] - b[m]) ** 2).mean() / 4))))
    lim = 0
    for q in np.arange(.1, .5, .01):  # SNR が 1 を割る周波数 = 実効分解能
        m = (f >= q - .01) & (f < q + .01); S = (a[m] * b[m].conj()).real.mean(); lim = q
        if S < (abs(a[m] - b[m]) ** 2).mean() / 4: break
    return np.array(o), 1 / lim
if __name__ == "__main__":
    rows, a, ref, rc, rad = load(); use = [r for r in rows if r["name"] in a]
    gs = sorted({group(r["name"]) for r in rows})
    with ProcessPoolExecutor(7, initializer=_init) as ex:
        pick = [r for g in gs for r in [q for q in use if group(q["name"]) == g][::4][:14]]
        e = dict(ex.map(resid, [(r, a[r["name"]], ref, rc, rad) for r in pick]))
        for g in gs:
            q = [r for r in rows if group(r["name"]) == g]; v = np.array([e[r["name"]] for r in pick if group(r["name"]) == g]); u = [r for r in q if r["name"] in a]
            th = [np.degrees(al.theta_of(a[r["name"]]["M"])) for r in u]
            print(g, f"枚数{len(q)} 採用{len(u)} ぼけ比{np.median([r['focus_ratio'] for r in q]):.2f} score{np.median([r['score'] for r in q]):.2f}", f"回転{min(th):.2f}〜{max(th):.2f}度 残差px 全体補正{np.median(v[:,0]):.3f} 局所補正後{np.median(v[:,1]):.3f} 最悪{v[:,1].max():.3f}" if u else "全て除外")
        A = [r for r in use if num(r["name"]) < 3919]; n = len(use)
        sets = {"基準28枚": A, "全採用": use, "上位75%": use[:round(n * .75)], "上位50%": use[:n // 2], "上位25%": use[:n // 4], "28枚以外": [r for r in use if num(r["name"]) >= 3919], "上位28枚": use[:28]}
        base = None; tmp = ROOT / "cache/judge"; tmp.mkdir(exist_ok=True); out = {}
        for k, s in sets.items():
            _, HA, HB, _ = stack_frames(ex, s, [a[r["name"]] for r in s], Config(workers=7, method="cfa"), tmp); v, lim = spec(HA, HB, rc); base = v if base is None else base
            out[k] = dict(n=len(s), amp=(v[:, 0] / base[:, 0]).tolist(), snr=v[:, 1].tolist(), limit_px=lim); print(f"{k} n={len(s)} 振幅比(6-10,4-6,3-4px) {(v[:,0]/base[:,0]).round(3)} SNR {v[:,1].round(2)} SNR比 {(v[:,1]/base[:,1]).round(2)} 分解限界 {lim:.2f}px/周期", flush=True)
    (ROOT / "reports/p2_judge.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
