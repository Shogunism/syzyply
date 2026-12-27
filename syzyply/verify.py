"""スタッキングが本当に効いたかを、条件を 1 つずつ変えた対照実験で測る。

フレームを 2 組に分け、基準画像も位置合わせも組ごとに独立に行う。両方の組に共通して写るものを
信号、食い違うものをノイズとみなすので、正解画像がなくても、ノイズを細部と取り違えずに測れる
（低温電子顕微鏡のフーリエリング相関と同じ考え方）。シャープ化前のリニア画像だけを比べる。
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import align as al, finish as fin
from .config import Config
from .develop import green_linear
from .pipeline import CHUNKS, _align, _each, _fnumber, _init, _key, _norm, pixel_of, score_all
from .rawio import read_crop

SIDE = 768            # 月の円盤に内接する正方形。縁の強い段差を測定に混ぜない
BAND = (1 / 8, 1 / 4)  # 「細部」= 周期 4-8 px の模様。結果を見てから選ばないよう固定する
NB = 96
SEEDS = 5             # 無作為抽出の繰り返し


def spectra(a, b, frames=2):
    """2 組の画像から (周波数, 信号パワー, ノイズパワー)。frames=1 は 1 枚あたりのノイズに換算する。"""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])); win /= np.sqrt((win ** 2).mean())
    A, B = (np.fft.rfft2((z - z.mean()) * win) for z in (a.astype(np.float64), b.astype(np.float64)))
    f = np.hypot(np.fft.fftfreq(a.shape[0])[:, None], np.fft.rfftfreq(a.shape[1])[None])
    n = min(NB, a.shape[0] // 4); idx = np.minimum((f / .5 * n).astype(int), n).ravel()  # 0.5 を超える四隅は使わない
    avg = lambda z: (np.bincount(idx, z.ravel(), n + 1) / np.maximum(np.bincount(idx, minlength=n + 1), 1))[:n] / a.size
    return (np.arange(n) + .5) / n * .5, avg((A * B.conj()).real), avg(np.abs(A - B) ** 2) / (2 if frames == 1 else 4)


def summarize(f, S, N):
    """細部帯域の信号の強さ・ノイズ・SNR と、信号がノイズを下回る周期（解像限界）。"""
    m = (f >= BAND[0]) & (f < BAND[1]); w = f[m]  # リングの画素数は周波数に比例する
    s, n = float((S[m] * w).sum() / w.sum()), float((N[m] * w).sum() / w.sum())
    snr = np.convolve(np.pad(S / np.maximum(N, 1e-12), 1, "edge"), np.ones(3) / 3, "valid")
    k = np.flatnonzero((snr < 1) & (f > .02))
    return dict(signal=max(s, 0) ** .5, noise=n ** .5, snr=(max(s, 0) / max(n, 1e-12)) ** .5, limit_px=float(1 / f[k[0]]) if len(k) else 2.0)


def measure(a, b, frames=2):
    f, S, N = spectra(a, b, frames); r = summarize(f, S, N); q = a.shape[0] // 3
    # 3x3 の区画ごとにも測り、場所によるばらつきから不確かさを見積もる
    reg = [summarize(*spectra(a[i * q:(i + 1) * q, j * q:(j + 1) * q], b[i * q:(i + 1) * q, j * q:(j + 1) * q], frames)) for i in range(3) for j in range(3)]
    return dict(**r, regions={k: [x[k] for x in reg] for k in ("signal", "snr")}, S=S.tolist(), N=N.tolist())


def ratio(x, y, key="snr"):
    """x / y の比と、およそ 95% の範囲。中心値も範囲も、同じ 3x3 区画の対数比から求める。"""
    d = np.log(np.maximum(x["regions"][key], 1e-6)) - np.log(np.maximum(y["regions"][key], 1e-6)); c = float(d.mean())
    e = 2.31 * float(d.std(ddof=1)) / len(d) ** .5  # t 分布、自由度 8
    return [float(np.exp(v)) for v in (c, c - e, c + e)]


def judge(r):
    """範囲が 1 をまたげば差なし。またがなくても 5% 未満の差は「わずかに」と書き、大きな効果に見せない。"""
    if r[1] <= 1 <= r[2]: return "差なし"
    return ("わずかに" if abs(np.log(r[0])) < np.log(1.05) else "") + ("有効" if r[0] > 1 else "逆効果")


def _align_green(job):
    r, refp, refkey, rc, rad, cdir, M0 = job
    out = cdir / f"{r['name']}.{_key('verify', r['key'], refkey)}.npz"
    if out.exists():
        with np.load(out) as d: return {k: d[k] for k in d.files}
    c = read_crop(r["crop"]); ref = np.load(refp); g = green_linear(c.cfa, c.black)
    try:
        M, cc = al.register_affine(ref, g, M0, rc, rad, 40, 1e-6)
    except cv2.error as e:
        return dict(error=str(e).splitlines()[0])
    d = dict(M=M, cc=cc, shifts=al.patch_shifts(ref, al.warp(g, M), rc, rad, 96, 48)); tmp = out.with_suffix(".tmp.npz"); np.savez(tmp, **d); tmp.replace(out)
    return d


def _mean_warp(job):
    acc = 0
    for r, M in job:
        c = read_crop(r["crop"]); acc = acc + al.warp(green_linear(c.cfa, c.black) * _norm(r), M)
    return acc


def base_maps(rc0, half, link):
    """測定する正方形の各画素が、その組の基準画像のどこに当たるか。"""
    y0, x0 = (int(round(v)) - SIDE // 2 for v in rc0); y, x = np.mgrid[y0:y0 + SIDE, x0:x0 + SIDE].astype(np.float32)
    if not half: return x, y
    T, F = link  # B 組は、A 組の座標 -> B 組の基準 -> フレーム、と座標だけを合成する
    return _apply(T, x + F[1][y0:y0 + SIDE, x0:x0 + SIDE], y + F[0][y0:y0 + SIDE, x0:x0 + SIDE])


def bend(px, py, shifts, shape, sigma):
    fy, fx = al.shift_field(shifts, shape, sigma); s = lambda z: cv2.remap(z, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return px + s(fx), py + s(fy)


def _sum(job):
    """各条件の合計。1 フレームの補間は条件によらず必ず 1 回にそろえる。"""
    items, rc0, link, sigma, conds = job
    acc = np.zeros((len(conds), 2, SIDE, SIDE), np.float32)
    for half, r, a, M_rough in items:
        want = [i for i, c in enumerate(conds) if r["name"] in c["names"][half]]
        if not want: continue
        c = read_crop(r["crop"]); g = green_linear(c.cfa, c.black) * _norm(r); px, py = base_maps(rc0, half, link); done = {}
        for i in want:
            mode = conds[i]["align"]
            if mode not in done:
                qx, qy = bend(px, py, a["shifts"], g.shape, sigma) if mode == "local" else (px, py)
                mx, my = _apply(M_rough if mode == "rough" else a["M"], qx, qy); done[mode] = cv2.remap(g, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
            acc[i, half] += done[mode]
    return acc


def _apply(M, x, y):
    return (M[0, 0] * x + M[0, 1] * y + M[0, 2]).astype(np.float32), (M[1, 0] * x + M[1, 1] * y + M[1, 2]).astype(np.float32)


def split(pool):
    """ABBA の順に配り、2 組の質をそろえる。"""
    return [[r for i, r in enumerate(pool) if (i % 4 not in (0, 3)) == h] for h in (0, 1)]


def plan(rows, seed=0):
    """比べる条件を決める。rows は rank() 済み。"""
    pool = [r for r in rows if not r["reject"] or r["used"]]; pool.sort(key=lambda r: r["rank"])
    H = split(pool); used = [[r["name"] for r in h if r["used"]] for h in H]
    k = min(map(len, used)); m = min(map(len, H))
    if k < 2: raise ValueError("検証には採用フレームが 4 枚以上必要です")
    C = []
    add = lambda key, label, names, align="local": C.append(dict(key=key, label=label, names=names, align=align, frames=sum(map(len, names))))
    add("full", "位置合わせ＋局所補正（本番と同じ）", used); add("affine", "全体の位置合わせのみ", used, "affine"); add("rough", "月の縁で大まかに合わせるだけ", used, "rough")
    top = lambda h, n: [r["name"] for r in h[:n]]
    n = 1
    while n < m: add(f"n{n}", f"上位 {2 * n}枚" if n > 1 else "ベスト 1枚", [top(h, n) for h in H]); n *= 2
    # 選別の対照は枚数をそろえる。全部を採用しているときは半数で比べる
    q = k if k <= .7 * m else m // 2
    if m - q >= 2 and q >= 2:
        add("top", f"上位から {2 * q}枚", [top(h, q) for h in H]); add("bottom", f"下位から {2 * q}枚", [[r["name"] for r in h[-q:]] for h in H])
        rng = np.random.default_rng(seed)
        for s in range(SEEDS): add(f"rand{s}", f"無作為に {2 * q}枚", [[h[i]["name"] for i in rng.choice(len(h), q, replace=False)] for h in H])
    return H, C


def align_halves(ex, H, cfg, cdir, progress=None, cancel=None):
    """2 組を、基準画像も位置合わせも独立に処理する。(items, A 組の中心, 組どうしのつなぎ, その相関)"""
    refs, centers, items = [], [], []
    for h, rs in enumerate(H):
        tag = "AB"[h]; b = rs[0]; c = read_crop(b["crop"]); rc, rad = tuple(float(v) for v in c.center), float(np.median([r["radius"] for r in rs]))
        p0 = cdir / f"ref0.{b['name']}.{b['key']}.npy"
        if not p0.exists(): np.save(p0, green_linear(c.cfa, c.black))
        k0 = _key("ref0", b["key"], rc, rad)
        a0 = _each(ex, _align, [(r, p0, k0, rc, rad, 0, cdir, None) for r in rs], f"検証 {tag}組の位置合わせ 1/2", progress, cancel)
        ok = [(r, a) for r, a in zip(rs, a0) if "error" not in a and a["cc"] >= cfg.min_cc]
        if len(ok) < 2: raise RuntimeError("位置合わせできたフレームが足りません")
        k1 = _key("vref1", k0, [r["key"] for r, _ in ok]); p1 = cdir / f"vref1.{k1}.npy"
        if not p1.exists():
            jobs = [(r, a["M"]) for r, a in ok]; np.save(p1, sum(_each(ex, _mean_warp, [jobs[i::CHUNKS] for i in range(CHUNKS) if jobs[i::CHUNKS]], f"検証 {tag}組の基準画像", progress, cancel)) / len(ok))
        a1 = _each(ex, _align_green, [(r, p1, k1, rc, rad, cdir, a["M"]) for r, a in ok], f"検証 {tag}組の位置合わせ 2/2", progress, cancel)
        for (r, _), a in zip(ok, a1):
            if "error" not in a: items.append((h, r, a, al.rigid(al.theta_of(a["M"]), r["center"][0] - rc[0], r["center"][1] - rc[1], rc)))
        refs.append(np.load(p1)); centers.append((rc, rad))
    (rcA, radA), (rcB, _) = centers
    T, _ = al.register(refs[0], refs[1], rcA, rcB, radA); T, cc = al.register_affine(refs[0], refs[1], T, rcA, radA)
    link = (T, al.shift_field(al.patch_shifts(refs[0], al.warp(refs[1], T), rcA, radA, 96, 48), refs[0].shape, cfg.field_sigma))
    return items, rcA, link, float(cc)


def verify(rows, cfg=None, cache="cache", log=print, progress=None, cancel=None):
    cfg = cfg or Config(); cdir = Path(cache); H, conds = plan(rows)
    with ProcessPoolExecutor(cfg.workers, initializer=_init) as ex:
        items, rcA, link, cc = align_halves(ex, H, cfg, cdir, progress, cancel)
        good = [{r["name"] for h, r, *_ in items if h == g} for g in (0, 1)]
        for c in conds: c["names"] = [[n for n in c["names"][h] if n in good[h]] for h in (0, 1)]; c["frames"] = sum(map(len, c["names"]))
        conds = [c for c in conds if all(c["names"])]
        light = [dict(names=[set(n) for n in c["names"]], align=c["align"]) for c in conds]
        acc = sum(_each(ex, _sum, [(items[i::CHUNKS * 2], rcA, link, cfg.field_sigma, light) for i in range(CHUNKS * 2) if items[i::CHUNKS * 2]], "検証 条件ごとの合成", progress, cancel))
    if progress: progress("検証 測定", 0, 0)
    out, img = {}, {}
    for c, z in zip(conds, acc):
        a, b = z[0] / len(c["names"][0]), z[1] / len(c["names"][1]); fr = 1 if c["key"] == "n1" else c["frames"]
        out[c["key"]] = dict(label=c["label"], frames=fr, **measure(a, b, fr)); img[c["key"]] = (a, b)
    A, B = img["full"]; null = measure(A, np.rot90(B, 2)); f = spectra(A, B)[0]
    out["null"] = dict(label="陰性対照（片方を180度回す）", frames=0, **null)
    res = dict(band_px=[1 / BAND[1], 1 / BAND[0]], freq=f.tolist(), halves=[len(h) for h in good], link_cc=cc, conditions=out, findings=findings(out))
    # 1 枚とスタックに「同じ」復元フィルタをかけた比較画像。違いはフレームの重ね合わせだけになる
    fn = _fnumber(rows[0]["exif"]) or 8.0; px = pixel_of(rows); es = np.nanmedian([r["edge_sigma"] for r in rows if r["used"]])
    sig = cfg.psf_sigma or float(np.sqrt(max(es ** 2 - (.42 * .55 * fn / px) ** 2 - 1 / 12, .05)))
    full = out["full"]; g = gain(f, full["S"], full["N"], fn, sig, cfg, px); S, N1, Nf = (np.array(v) for v in (full["S"], out["n1"]["N"], full["N"]))
    res["restored_noise"] = dict(single=float(np.sqrt((N1 * g * g * f).sum() / (S * g * g * f).sum())), stack=float(np.sqrt((Nf * g * g * f).sum() / (S * g * g * f).sum())))
    s, F = img["n1"][0], (A + B) / 2; pics = dict(single=s, single_restored=restore(s, f, g), stack=F, stack_restored=restore(F, f, g))
    for v in res["findings"]: log(f"  [{v['verdict']}] {v['title']}: {v['text']}")
    return res, pics


def gain(f, S, N, fn, sig, cfg, px=5.12):
    snr = np.maximum(S, 0) / np.maximum(N, 1e-12); w = np.minimum.accumulate(snr / (1 + snr)) * np.clip(2 * np.minimum.accumulate(snr), 0, 1)
    v = np.clip(f * .55 * fn / px, 0, 1); H = 2 / np.pi * (np.arccos(v) - v * np.sqrt(1 - v * v)) * np.sinc(f) * np.exp(-2 * (np.pi * sig * f) ** 2)
    g = np.minimum(1 / np.maximum(H, 1e-3), cfg.max_gain) * w; g[f < .01] = 1
    return g


def restore(img, f, g):
    P = 64; p = np.pad(img, P, mode="reflect"); q = np.hypot(np.fft.fftfreq(p.shape[0])[:, None], np.fft.rfftfreq(p.shape[1])[None])
    return np.fft.irfft2(np.fft.rfft2(p) * np.interp(q, f, g), p.shape)[P:-P, P:-P].astype(np.float32)


def findings(c):
    """対照実験の結論。良くない結果もそのまま書く。"""
    full, one = c["full"], c["n1"]; out = []
    pct = lambda r: f"{r[0]:.2f}倍（{r[1]:.2f}〜{r[2]:.2f}）"
    r = ratio(full, one); s = ratio(full, one, "signal")
    out.append(dict(key="stack", title="重ねる効果", ratio=r, verdict=judge(r), text=f"ベスト1枚と比べ、細部のSNRは {pct(r)}。解像限界は {one['limit_px']:.1f} → {full['limit_px']:.1f} px（小さいほど細かい）"))
    out.append(dict(key="blur", title="重ねたことによるぼけ", ratio=s, verdict={"有効": "鮮明になった", "わずかに有効": "わずかに鮮明", "逆効果": "ぼけた", "わずかに逆効果": "わずかにぼけた"}.get(judge(s), "差なし"), text=f"シャープ化前の細部の強さは {pct(s)}。1 未満なら重ねたことで少しぼけている"))
    for k, base, t in (("align", "rough", "精密な位置合わせの効果"), ("local", "affine", "局所補正の効果")):
        x, y = (c["affine"], c["rough"]) if k == "align" else (full, c["affine"]); r = ratio(x, y); s = ratio(x, y, "signal")
        out.append(dict(key=k, title=t, ratio=r, verdict=judge(r), text=f"{y['label']}と比べ、細部のSNRは {pct(r)}、細部の強さは {pct(s)}"))
    rnd = [v for k, v in c.items() if k.startswith("rand")]
    if "top" in c and rnd:
        q = [x["snr"] for x in rnd]; mid = sorted(rnd, key=lambda x: x["snr"])[len(rnd) // 2]; r = ratio(c["top"], mid); s = ratio(c["top"], mid, "signal")
        v = judge(r); v = "差なし" if min(q) <= c["top"]["snr"] <= max(q) else v
        out.append(dict(key="select", title="選別の効果", ratio=r, verdict=v, text=f"同じ {c['top']['frames']}枚を無作為に選んだ場合と比べ、細部のSNRは {pct(r)}、細部の強さは {pct(s)}。下位から選ぶとSNRは {c['bottom']['snr'] / mid['snr']:.2f}倍"))
    if "top" in c:
        r = ratio(full, c["top"])
        if full["frames"] > c["top"]["frames"]: out.append(dict(key="count", title="枚数を増やす効果", ratio=r, verdict=judge(r), text=f"上位 {c['top']['frames']}枚だけの場合と比べ、{full['frames']}枚では細部のSNRが {pct(r)}"))
    z = c["null"]; ok = z["snr"] < .1 * full["snr"] and z["limit_px"] > 2 * full["limit_px"]
    out.append(dict(key="null", title="測定の健全性", ratio=None, verdict="正常" if ok else "要注意", text=f"信号がないはずの組み合わせでは、細部のSNRが本番の {z['snr'] / max(full['snr'], 1e-9):.1%} だった（0% に近いほど正しく測れている）"))
    return out


def save_report(res, pics, out):
    """verify.json と、1 枚で結論が分かる verify.png。"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib import font_manager
    import matplotlib
    have = {f.name for f in font_manager.fontManager.ttflist}; fonts = [f for f in ("Yu Gothic", "Meiryo", "Noto Sans CJK JP", "Hiragino Sans") if f in have] + ["DejaVu Sans"]
    out = Path(out); out.mkdir(parents=True, exist_ok=True); (out / "verify.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf8")
    with matplotlib.rc_context({"font.family": fonts, "axes.spines.top": False, "axes.spines.right": False, "text.color": "#1f1f1f", "axes.edgecolor": "#b5b5b5", "axes.labelcolor": "#5c5c5c", "xtick.color": "#5c5c5c", "ytick.color": "#5c5c5c"}):
        fig = Figure(figsize=(15, 11.6), facecolor="white"); FigureCanvasAgg(fig); gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 1.1, 1.0], hspace=.36, wspace=.08, left=.05, right=.98, top=.93, bottom=.05)
        fig.text(.05, .965, headline(res), fontsize=16, weight="bold"); v = crop_views(pics)
        for i, (t, z) in enumerate(v): ax = fig.add_subplot(gs[0, i]); ax.imshow(z, cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax.set_title(t, fontsize=11, loc="left"); ax.axis("off")
        ax = fig.add_subplot(gs[1, :2]); f = np.array(res["freq"]); c = res["conditions"]
        for k, col, t in (("full", "#2a78d6", f"スタック {c['full']['frames']}枚"), ("n1", "#eb6834", "ベスト 1枚"), ("null", "#8a8a8a", "陰性対照")):
            y = np.sqrt(np.maximum(np.array(c[k]["S"]) / np.maximum(c[k]["N"], 1e-12), 1e-4)); m = f > .02; ax.plot(f[m], y[m], color=col, lw=2, label=t)
        ax.axhline(1, color="#5c5c5c", lw=1, ls=(0, (4, 3))); ax.text(.497, 1.12, "信号 = ノイズ", ha="right", fontsize=9, color="#5c5c5c"); ax.axvspan(*BAND, color="#000000", alpha=.05, lw=0); ax.text(sum(BAND) / 2, .985, "細部の帯域", ha="center", va="top", fontsize=9, color="#5c5c5c", transform=ax.get_xaxis_transform())
        ax.set(yscale="log", ylim=(.03, None), xlim=(.02, .5), xlabel="模様の周期 [px]（右ほど細かい）", ylabel="SNR"); ax.set_yticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"]); ax.set_xticks([.05, .1, .125, .2, .25, .333, .5], ["20", "10", "8", "5", "4", "3", "2"]); ax.legend(frameon=False, fontsize=10, loc="upper right"); ax.set_title("細かさごとの SNR", fontsize=12, loc="left")
        ax = fig.add_subplot(gs[1, 2:]); box = ax.get_position(); ax.set_position([box.x0 + .05, box.y0, box.width - .05, box.height])
        q = sorted([v for k, v in c.items() if k.startswith("n") and k[1:].isdigit()] + [c["full"]], key=lambda v: v["frames"]); n = np.array([v["frames"] for v in q]); y = np.array([v["snr"] for v in q])
        ax.plot(n, y[0] * np.sqrt(n), color="#8a8a8a", lw=1.5, ls=(0, (4, 3)), label="理論値（√枚数）"); ax.plot(n, y, color="#2a78d6", lw=2, marker="o", ms=7, label="実測")
        t = [v for v in (1, 2, 4, 8, 16, 32, 64, 128, 256) if v <= n[-1]]; ax.set(xscale="log", yscale="log", xlabel="重ねた枚数（上位から）", ylabel="細部の SNR"); ax.set_xticks(t, [str(v) for v in t]); t = [v for v in (.5, 1, 2, 5, 10, 20, 50) if y[0] * .8 <= v <= y.max() * 1.5]; ax.set_yticks(t, [f"{v:g}" for v in t]); ax.minorticks_off(); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("枚数と SNR", fontsize=12, loc="left")
        ax = fig.add_subplot(gs[2, :]); ax.axis("off"); fs = res["findings"]
        for i, r in enumerate(fs):
            yy = .96 - i / max(len(fs), 1); ax.text(0, yy, r["title"], fontsize=11, weight="bold", va="top"); ax.text(.17, yy, r["verdict"], fontsize=11, weight="bold", va="top"); ax.text(.255, yy, r["text"], fontsize=10.5, va="top", color="#3d3d3d")
        fig.savefig(out / "verify.png", dpi=110)
    return out / "verify.png"


def crop_views(pics, size=260):
    """最も模様の多い場所を、4 枚とも同じトーンで切り出す（表示専用の 8bit）。"""
    d = cv2.boxFilter(al.highpass(pics["stack"], 1.5, 8) ** 2, -1, (size, size)); h = size // 2; _, _, _, (x, y) = cv2.minMaxLoc(d[h:-h, h:-h]); cut = lambda z: z[y:y + size, x:x + size][::-1, ::-1]
    lo, hi = np.percentile(cut(pics["stack_restored"]), (.3, 99.7)); lab = (("single", "ベスト 1枚"), ("stack", "スタック"), ("single_restored", "ベスト 1枚 ＋ 同じシャープ化"), ("stack_restored", "スタック ＋ 同じシャープ化"))
    return [(t, (np.clip((cut(pics[k]) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)) for k, t in lab]


def headline(res):
    c = res["conditions"]; r = {f["key"]: f for f in res["findings"]}["stack"]
    return f"スタッキングは{r['verdict']}でした。細部のSNRは 1枚の {r['ratio'][0]:.1f}倍、見える細かさは {c['n1']['limit_px']:.1f} → {c['full']['limit_px']:.1f} px です。" if r["ratio"][1] > 1 else f"スタッキングの効果は確認できませんでした（細部のSNRは 1枚の {r['ratio'][0]:.2f}倍）。"


def run_verify(src, out, cfg=None, cache=None, log=print, progress=None, cancel=None):
    cfg = cfg or Config(); out = Path(out); cdir = Path(cache or out / "cache"); rows = score_all(src, cfg, cdir, log, progress, cancel)
    res, pics = verify(rows, cfg, cdir, log, progress, cancel); p = save_report(res, pics, out); log(f"完了 -> {p}")
    return res, pics
