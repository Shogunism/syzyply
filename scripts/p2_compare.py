"""Phase 2: 合成方式の比較。半分ずつのスタックの相互スペクトルで振幅とSNRを測る。"""
import sys
from common import *
from syzyply.config import Config
from syzyply.pipeline import run
def spec(rgb, A, B, s, rc, ch):
    n = int(800 * s); c = [int((v + .5) * s) - n // 2 for v in rc]; w = np.outer(np.hanning(n), np.hanning(n))
    F = [np.fft.rfft2((z[ch][c[0]:c[0] + n, c[1]:c[1] + n] - 700 * (1 if ch == 1 else z[ch].max() * 0)) * w) / s**2 for z in (A, B)]
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]) * s; o = []
    for lo, hi in ((1/10, 1/6), (1/6, 1/4), (1/4, 1/3), (1/3, 1/2.2)):
        m = (f >= lo) & (f < hi); S = (F[0][m] * F[1][m].conj()).real.mean(); N = (abs(F[0][m] - F[1][m]) ** 2).mean() / 4; o.append((np.sqrt(max(S, 0)), max(S, 0) / N))
    return np.array(o)
cases = {"cfa": dict(method="cfa"), "linear": dict(method="linear"), "cfa_1.5x": dict(scale=1.5), "weighted": dict(combine="weighted"), "sigma": dict(combine="sigma"), "top50": dict(top_percent=50.0), "no_local": dict(local_align=False)}
if __name__ == "__main__":
    SET = sys.argv[1]; base = None
    for k in (sys.argv[2:] or cases):
        cfg = Config(workers=7, **cases[k]); r = run(ROOT / "data" / SET, ROOT / f"output/{SET}/{k}", cfg, ROOT / f"cache/{SET}", log=lambda m: print("  ", m) if "完了" in m or k == "cfa" else None)
        rc = np.load(ROOT / f"cache/{SET}/last_stack.npz")["center"]; v = {c: spec(*r, cfg.scale, rc, i) for i, c in enumerate("RGB")}
        base = base or v
        for c in "GR": print(f"{k:9s} {c} amp(6-10,4-6,3-4,2.2-3px) {(v[c][:,0]/base[c][:,0]).round(3)}  SNR比 {(np.sqrt(v[c][:,1]/base[c][:,1])).round(3)}  SNR {np.sqrt(v[c][:,1]).round(2)}", flush=True)
