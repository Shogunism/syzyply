"""V6: 採用率別スタック vs 同枚数ランダム。選別は緑1のスコアだけで行い、
解像感は緑1スタック×緑2スタックの相互スペクトル（ノイズが打ち消し合う）で測る。"""
import json, time
from concurrent.futures import ProcessPoolExecutor
import tifffile
from common import *
from syzyply.align import disk_mask, shift_field, warp_local
from v5c_local import split
N, n = len(NAMES), 900
PF = str(ROOT / "cache/fft.c64"); FSH = (N, 3, n, n // 2 + 1)
BANDS = {"3-4px": (1/4, 1/3), "4-6px": (1/6, 1/4), "6-10px": (1/10, 1/6)}


def fft(i):
    al = np.load(ROOT / "cache/align_affine.npz"); rc = al["center"]; g, c = load_green(NAMES[i]); a, b = split(c)
    F = shift_field(al["shifts"][i], g.shape, 30.0); m = disk_mask(g.shape, rc, R * .9)
    win = cv2.GaussianBlur(disk_mask(g.shape, rc, R * .75).astype(np.float32), (0, 0), 12)
    y, x = int(rc[0]) - n // 2, int(rc[1]) - n // 2
    # 局所スコア: 緑1の帯域エネルギー
    out = np.memmap(PF, np.complex64, "r+", shape=FSH)
    for k, z in enumerate((a, b)):
        w = warp_local(z, al["M"][i], F); w = w * 700 / w[m].mean()
        out[i, k] = np.fft.rfft2(((w - 700) * win)[y:y + n, x:x + n])
        if k == 0:
            loc = cv2.GaussianBlur((cv2.GaussianBlur(w, (0, 0), 1.2) - cv2.GaussianBlur(w, (0, 0), 2.4)) ** 2, (0, 0), 30)[y:y + n:30, x:x + n:30]
    # 剛体+アフィンのみ（局所補正なし）の比較用
    w = warp_local(b, al["M"][i], (np.zeros(g.shape, np.float32),) * 2); w = w * 700 / w[m].mean()
    out[i, 2] = np.fft.rfft2(((w - 700) * win)[y:y + n, x:x + n])
    return loc


if __name__ == "__main__":
    t = time.time(); np.memmap(PF, np.complex64, "w+", shape=FSH).flush()
    with ProcessPoolExecutor(6) as ex: loc = np.array(list(ex.map(fft, range(N))))
    F = np.memmap(PF, np.complex64, "r", shape=FSH); z = np.load(ROOT / "cache/scores.npz"); K = list(z["keys"])
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]; f = np.hypot(fy, fx)
    B = {k: (f >= lo) & (f < hi) for k, (lo, hi) in BANDS.items()}
    sub = {k: np.array(F[:, :, m]) for k, m in B.items()}  # frame, half, coef
    zs = lambda v: (v - v[23:].mean()) / v[23:].std()
    comp = zs(z["A"][:, K.index("tenengrad")]) + zs(z["A"][:, K.index("bandpower")])

    def q(idx, w=None, h=1):
        w = np.ones(len(idx)) if w is None else w; w = w / w.sum(); o = []
        for k in BANDS:
            s = np.tensordot(w, sub[k][idx][:, [0, h]], 1); S = (s[0] * s[1].conj()).real.mean(); D = (abs(s[0] - s[1]) ** 2).mean() / 4
            o.append((S, D))
        return np.array(o)
    sharp = np.arange(23, N); base = q(sharp); rng = np.random.default_rng(0); order = sharp[np.argsort(-comp[sharp])]
    rel = lambda o: np.sqrt(np.maximum(o[:, 0], 0) / base[:, 0])
    print("107 sharp frames. amplitude relative to all107 (3-4,4-6,6-10px) | SNR relative")
    snr = lambda o: np.sqrt((np.maximum(o[:, 0], 0) / o[:, 1]) / (base[:, 0] / base[:, 1])); rows = []
    for p in (5, 10, 20, 30, 50, 100):
        k = max(1, round(107 * p / 100)); s = q(order[:k]); rd = np.array([rel(q(rng.choice(sharp, k, False))) for _ in range(40)]); wst = rel(q(order[-k:]))
        rows.append(dict(pct=p, n=k, top=rel(s).tolist(), rand=rd.mean(0).tolist(), rand_sd=rd.std(0).tolist(), worst=wst.tolist(), snr=snr(s).tolist()))
        print(f"{p:3d}% n={k:3d} top={rel(s).round(3)} rand={rd.mean(0).round(3)}±{rd.std(0).round(3)} worst={wst.round(3)} snr={snr(s).round(2)}")
    al = q(np.arange(N)); print("all130 amp", rel(al).round(3), "snr", snr(al).round(2)); rows.append(dict(pct="all130", n=130, top=rel(al).tolist(), snr=snr(al).tolist()))
    w = np.clip(comp[sharp] - comp[sharp].min() + .5, 0, None); s = q(sharp, w); print("weighted107", rel(s).round(3), snr(s).round(2))
    nl = np.array([np.sqrt(max((lambda s: (s[0] * s[1].conj()).real.mean())(sub[k][sharp][:, [0, 2]].mean(0)), 0) / base[j, 0]) for j, k in enumerate(BANDS)])
    print("no-local (one half) cross amp", nl.round(3))
    L = loc[23:, 5:25, 5:25]; L = L / L.mean(0); print("local score: CV within frame %.3f, between frames %.3f" % (L.std((1, 2)).mean(), L.mean((1, 2)).std()))
    (ROOT / "reports/v6.json").write_text(json.dumps(rows, indent=1))
    # 画像出力（表示は 180 度回転で正立）
    a = np.memmap(ROOT / "cache/aligned.f32", np.float32, "r", shape=(N, 1344, 1344)); d = ROOT / "reports/stacks"; d.mkdir(exist_ok=True)
    def save(tag, idx):
        im = np.mean([a[i] for i in idx], 0)[::-1, ::-1]; tifffile.imwrite(d / f"green_{tag}.tif", np.clip(im * 40, 0, 65535).astype(np.uint16)); return im
    ims = {f"top{r['pct']:02d}": save(f"top{r['pct']:02d}_n{r['n']}", order[:r["n"]]) for r in rows[:-1]}; ims["all130"] = save("all130", range(N)); ims["single"] = save("best1", order[:1])
    np.savez(ROOT / "cache/stacks.npz", order=order, comp=comp, **ims); print(f"{time.time()-t:.0f}s")
