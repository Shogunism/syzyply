"""読み込み -> 評価 -> 選別 -> 位置合わせ -> 合成 -> 仕上げ。

フレーム単位の結果はすべてキャッシュするので、中断しても続きから再開する。
原本の RAW は読み取りでしか開かない。
"""
import hashlib, json, os, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import rawpy

from . import align as al, finish as fin
from .camera import KNOWN, profile
from .config import VERSION, Config
from .develop import green_linear
from .focus import edge_sigma, ideal_sigma, verdict
from .metrics import REGISTRY, evaluate, noise_gain
from .rawio import CROP, RAW_EXTS, load_crop, read_crop, read_exif, save_crop
from .stack import channel_linear, frame_contribution, robust_combine


CHUNKS = 6  # 合成の分割数。並列数と切り離し、どの PC でも加算順（=結果の末尾の桁）を同じにする


class Cancelled(Exception):
    """利用者による中断。済んだフレームはキャッシュに残る。"""


def _each(ex, fn, jobs, stage="", progress=None, cancel=None):
    """順序を保って並列実行し、進捗を通知する。中断時は実行中の分だけ待ってから抜ける。"""
    fs = [ex.submit(fn, j) for j in jobs]; left = set(fs)
    if progress: progress(stage, 0, len(fs))
    while left:
        if cancel is not None and cancel.is_set():
            for f in fs: f.cancel()
            wait([f for f in fs if not f.cancelled()])
            raise Cancelled()
        done, left = wait(left, timeout=.2, return_when=FIRST_COMPLETED)
        for f in done: f.result()
        if progress and done: progress(stage, len(fs) - len(left), len(fs))
    return [f.result() for f in fs]


def _init():
    cv2.setNumThreads(1)


def _key(*parts):
    return hashlib.sha256(json.dumps([VERSION, *parts], sort_keys=True, default=str).encode()).hexdigest()[:16]


def _atomic_json(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(json.dumps(obj), encoding="utf8"); tmp.replace(path)


def _fnumber(ex):
    a, _, b = ex.get("FNumber", "").partition("/")
    return float(a) / float(b or 1) if a else 0.0


def _score(job):
    src, cdir, cam = job; nz, size, px = cam["noise"], cam["size"], cam["pixel_um"]
    ks, kp = [size] if size != CROP else [], [px] if px != KNOWN["ILCE-7M4"]["pixel_um"] else []  # α7 IV の以前のキャッシュはそのまま使える
    st = src.stat(); key = _key("score", src.name, st.st_size, st.st_mtime_ns, nz, sorted(REGISTRY), *ks, *kp)
    out, crop = cdir / f"{src.stem}.{key}.json", cdir / f"{src.stem}.{_key('crop', src.name, st.st_size, st.st_mtime_ns, *ks)}.npz"
    if out.exists() and crop.exists():
        return json.loads(out.read_text(encoding="utf8"))
    r = dict(name=src.stem, crop=str(crop), key=key, ok=False)
    try:
        if not crop.exists(): save_crop(crop, load_crop(src, size))
        c = read_crop(crop); g = green_linear(c.cfa, c.black); m = al.disk_mask(g.shape, c.center, c.radius * .9)
        ex = read_exif(src); mean = float(g[m].mean()); s = 700 / mean
        iso = float(ex["ISOSpeedRatings"] or nz[2]); nv = (nz[0] * iso / nz[2] * mean + nz[1]) * s * s
        fn = _fnumber(ex); es = edge_sigma(c.cfa.astype(np.float32) - c.black, c.center, c.radius)
        r.update(ok=True, digest=hashlib.sha256(c.cfa.tobytes()).hexdigest(), exif=ex, edge_sigma=es, focus_ratio=es / ideal_sigma(fn, px) if fn else float("nan"), mean=mean, pixel_um=px, noise=list(nz), center=[float(v) for v in c.center], radius=c.radius,
                 clipped=float((c.cfa >= c.white - 1).mean()), metrics=evaluate(g * s, m, nv, noise_gain()))
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {e}"
        return r  # 失敗はキャッシュせず、次回に再試行する
    _atomic_json(out, r)
    return r


def rank(rows, cfg):
    """除外判定と総合スコア。手動の include / exclude が常に優先。"""
    ok = [r for r in rows if r["ok"]]
    if not ok: raise RuntimeError("読み込めるフレームがありません")
    seen = {}
    for r in sorted(ok, key=lambda r: (len(r["name"]), r["name"])):  # 同じ画像のコピーを二重に数えない
        r["dup"] = seen.setdefault(r.get("digest", r["name"]), r["name"]); r["dup"] = "" if r["dup"] == r["name"] else r["dup"]
    bp = np.array([r["metrics"]["bandpower"] for r in ok]); mean = np.array([r["mean"] for r in ok])
    good = np.percentile(bp, 90)
    for r, b, m in zip(ok, bp, mean):
        why = ["重複"] if r["dup"] else []
        if b < cfg.blur_reject * good: why.append("ぼけ")
        if abs(m / np.median(mean) - 1) > .3: why.append("露出")
        if r["clipped"] > 1e-4: why.append("白飛び")
        r["reject"] = why
    ref = [r for r in ok if not r["reject"]] or ok
    for r in ok:
        z = [w * (r["metrics"][k] - np.mean(v)) / (np.std(v) + 1e-12) for k, w in cfg.weights.items() for v in [[q["metrics"][k] for q in ref]]]
        r["score"] = float(sum(z) / sum(cfg.weights.values()))
    known = {r["name"] for r in ok}
    miss = (set(cfg.include) | set(cfg.exclude)) - known
    if miss: raise ValueError(f"指定されたフレームがありません: {sorted(miss)}")
    pool = [r for r in ok if not r["reject"] and r["name"] not in cfg.exclude]
    pool.sort(key=lambda r: -r["score"])
    n = cfg.top_count or max(1, round(len(pool) * cfg.top_percent / 100))
    chosen = {r["name"] for r in pool[:n]} | (set(cfg.include) - set(cfg.exclude))
    ok.sort(key=lambda r: -r["score"])
    for i, r in enumerate(ok): r["rank"], r["used"] = i + 1, r["name"] in chosen
    return ok


def _align(job):
    r, refp, refkey, rc, rad, stage, cdir, M0 = job
    out = cdir / f"{r['name']}.{_key('align', r['key'], refkey, stage)}.npz"
    if out.exists():
        d = np.load(out); return {k: d[k] for k in d.files}
    c = read_crop(r["crop"]); ref = np.load(refp); g = green_linear(c.cfa, c.black)
    try:
        if stage == 0:
            M, cc = al.register(ref, g, rc, c.center, rad, iters=40, eps=1e-6)
            M, cc = al.register_affine(ref, g, M, rc, rad, 40, 1e-6); d = dict(M=M, cc=cc)
        else:
            M, cc = al.register_affine(ref, g, M0, rc, rad, 40, 1e-6)
            shifts = al.patch_shifts(ref, al.warp(g, M), rc, rad, 96, 48)
            # 色ごとのずれ（大気の色分散と倍率色収差）はフレーム内の位置で変わるため個別に測る
            cfa = c.cfa.astype(np.float32) - c.black
            Mr, Mb = (al.register_affine(ref, channel_linear(cfa, k), M, rc, rad, 40, 1e-6)[0] for k in (0, 2))
            d = dict(M=M, cc=cc, shifts=shifts, Mr=Mr, Mb=Mb)
    except cv2.error as e:
        return dict(error=str(e).splitlines()[0])
    tmp = out.with_suffix(".tmp.npz"); np.savez(tmp, **d); tmp.replace(out)
    return d


def _norm(r):
    return 700.0 / r["mean"]


def _accumulate(job):
    items, cfg, method = job
    num = den = None
    for r, a, w, half in items:
        c = read_crop(r["crop"]); cfa = (c.cfa.astype(np.float32) - c.black) * _norm(r)
        F = al.shift_field(a["shifts"], cfa.shape, cfg.field_sigma) if cfg.local_align else None
        for ch, k in enumerate(("Mr", "M", "Mb")):
            v, q = frame_contribution(cfa, ch, a[k], F, method, cfg.scale)
            if num is None:
                num = np.zeros((2, 3, *v.shape), np.float32); den = np.zeros_like(num)
            num[half, ch] += w * v; den[half, ch] += w * q
    return num, den


def _warp_to(job):
    i, n, r, a, cfg, path, shape = job
    c = read_crop(r["crop"]); cfa = (c.cfa.astype(np.float32) - c.black) * _norm(r)
    F = al.shift_field(a["shifts"], cfa.shape, cfg.field_sigma) if cfg.local_align else None
    mm = np.memmap(path, np.float32, "r+", shape=(n, *shape))
    for ch, k in enumerate(("Mr", "M", "Mb")): mm[i, ch] = frame_contribution(cfa, ch, a[k], F, "linear", cfg.scale)[0]


def _tile(job):
    path, n, shape, y0, y1, mode = job
    mm = np.memmap(path, np.float32, "r", shape=(n, *shape))
    cube = np.array(mm[:, :, y0:y1])
    return y0, np.stack([robust_combine(cube[h::2], mode) for h in (0, 1)]), robust_combine(cube, mode)


def stack_frames(ex, used, aligns, cfg, cdir, stage="合成", progress=None, cancel=None):
    """(スタック, 半分A, 半分B)。それぞれ (3, H, W)。"""
    n = len(used); robust = cfg.combine in ("sigma", "median")
    method = cfg.method if cfg.method != "auto" else ("linear" if robust or n < 40 else "cfa")
    if robust:
        shape = (3, *(int(round(n * cfg.scale)) for n in read_crop(used[0]["crop"]).cfa.shape)); path = str(cdir / "cube.f32")
        np.memmap(path, np.float32, "w+", shape=(n, *shape)).flush()
        try:
            _each(ex, _warp_to, [(i, n, r, a, cfg, path, shape) for i, (r, a) in enumerate(zip(used, aligns))], stage, progress, cancel)
            H = shape[1]; step = 64; full = np.zeros(shape, np.float32); halves = np.zeros((2, *shape), np.float32)
            for y0, h, f in _each(ex, _tile, [(path, n, shape, y, min(y + step, H), cfg.combine) for y in range(0, H, step)], stage, progress, cancel):
                halves[:, :, y0:y0 + f.shape[1]] = h; full[:, y0:y0 + f.shape[1]] = f
        finally:
            os.remove(path)
        return full, halves[0], halves[1], method
    w = np.ones(n)
    if cfg.combine == "weighted":
        s = np.array([r["score"] for r in used]); w = np.clip(s - s.min() + .5, .5, None); w /= w.mean()
    items = [(r, a, float(wi), i % 2) for i, (r, a, wi) in enumerate(zip(used, aligns, w))]
    num = den = 0
    for a, b in _each(ex, _accumulate, [(items[i::CHUNKS], cfg, method) for i in range(CHUNKS) if items[i::CHUNKS]], stage, progress, cancel):
        num = num + a; den = den + b
    div = lambda a, b: a / np.where(np.abs(b) < .05, .05, b)
    return div(num.sum(0), den.sum(0)), div(num[0], den[0]), div(num[1], den[1]), method


def pixel_of(rows):
    """画素の間隔[um]。0.3.0 までのキャッシュには入っていない（α7 IV のみだった）。"""
    return rows[0].get("pixel_um") or KNOWN["ILCE-7M4"]["pixel_um"]


def _paths(src):
    p = []
    for s in ([src] if isinstance(src, (str, Path)) else src):
        s = Path(s); p += sorted(q for q in s.iterdir() if q.suffix.lower() in RAW_EXTS) if s.is_dir() else [s]
    if len({q.stem for q in p}) != len(p): raise ValueError("同じ名前の RAW が複数あります")
    if not p: raise FileNotFoundError(f"RAW (ARW / NEF) がありません: {src}")
    return p


def score_all(src, cfg, cache, log=print, progress=None, cancel=None):
    cdir = Path(cache); cdir.mkdir(parents=True, exist_ok=True); paths = _paths(src)
    cam = profile(paths, cfg, cdir)
    with ProcessPoolExecutor(cfg.workers, initializer=_init) as ex:
        rows = _each(ex, _score, [(p, cdir, cam) for p in paths], "読み込みと評価", progress, cancel)
    for r in rows:
        if not r["ok"]: log(f"  読み込み失敗 {r['name']}: {r['error']}")
    kinds = sorted({r["exif"].get("Model", "") for r in rows if r["ok"]})
    if len(kinds) > 1: raise ValueError("違う機種の写真が混ざっています（" + "、".join(k or "不明" for k in kinds) + "）。機種ごとに分けてください")
    return rank(rows, cfg)


def write_ranking(rows, path):
    ks = sorted(rows[0]["metrics"])
    lines = [",".join(["rank", "name", "used", "score", "reject", "focus_ratio", *ks])]
    for r in rows: lines.append(",".join([str(r["rank"]), r["name"], str(int(r["used"])), f"{r['score']:.4f}", "+".join(r["reject"]), f"{r['focus_ratio']:.3f}", *(f"{r['metrics'][k]:.6g}" for k in ks)]))
    Path(path).write_text("\n".join(lines), encoding="utf-8-sig")


def run(src, out, cfg=None, cache=None, log=print, progress=None, cancel=None):
    cfg = cfg or Config(); cfg.validate(); t0 = time.time()
    out = Path(out); out.mkdir(parents=True, exist_ok=True); cdir = Path(cache or out / "cache")
    if out.resolve() in {q.resolve().parent for q in _paths(src)}: raise ValueError("出力先は入力フォルダと別にしてください")
    tick = lambda m: log(f"[{time.time()-t0:5.0f}s] {m}")
    rows = score_all(src, cfg, cdir, log, progress, cancel); used = [r for r in rows if r["used"]]
    tick(f"評価 {len(rows)}枚 / 除外 {sum(bool(r['reject']) for r in rows)}枚 / 採用 {len(used)}枚")
    fr = float(np.nanmedian([r["focus_ratio"] for r in used])); log(f"  ピント: 縁のぼけ幅は理想の {fr:.2f}倍 -> {verdict(fr)}")
    best = used[0]; c = read_crop(best["crop"]); rc, rad = tuple(float(v) for v in c.center), float(np.median([r["radius"] for r in used]))
    with ProcessPoolExecutor(cfg.workers, initializer=_init) as ex:
        ref0 = cdir / f"ref0.{best['name']}.{best['key']}.npy"
        if not ref0.exists(): np.save(ref0, green_linear(c.cfa, c.black))
        k0 = _key("ref0", best["key"], rc, rad)
        a0 = _each(ex, _align, [(r, ref0, k0, rc, rad, 0, cdir, None) for r in used], "位置合わせ 1/2", progress, cancel)
        keep = [i for i, a in enumerate(a0) if "error" not in a and a["cc"] >= cfg.min_cc]
        lost = [used[i]["name"] for i in range(len(used)) if i not in keep]
        if lost: log(f"  位置合わせ失敗で除外: {lost}")
        used, a0 = [used[i] for i in keep], [a0[i] for i in keep]
        if not used: raise RuntimeError("位置合わせできたフレームがありません")
        tick("位置合わせ 1/2（最良フレーム基準）")
        k1 = _key("ref1", k0, [r["key"] for r in used]); ref1 = cdir / f"ref1.{k1}.npy"
        if not ref1.exists():
            tmp = Config(**{**asdict(cfg), "local_align": False, "method": "linear", "combine": "mean", "scale": 1.0})
            g = stack_frames(ex, used, [dict(M=a["M"], Mr=a["M"], Mb=a["M"], shifts=None) for a in a0], tmp, cdir, "基準画像の作成", progress, cancel)[0][1]
            np.save(ref1, g.astype(np.float32))
        th = np.degrees([al.theta_of(a["M"]) for a in a0]); log(f"  月の回転 {th.min():.2f} 〜 {th.max():.2f} 度を補正")
        a1 = _each(ex, _align, [(r, ref1, k1, rc, rad, 1, cdir, a["M"]) for r, a in zip(used, a0)], "位置合わせ 2/2", progress, cancel)
        keep = [i for i, a in enumerate(a1) if "error" not in a]; used, a1 = [used[i] for i in keep], [a1[i] for i in keep]
        tick("位置合わせ 2/2（スタック基準・局所・色別）")
        np.savez(cdir / "last_align.npz", names=[r["name"] for r in used], crops=[r["crop"] for r in used], M=[a["M"] for a in a1], shifts=[a["shifts"] for a in a1], cc=[a["cc"] for a in a1], ref=str(ref1), center=rc, radius=rad)
        rgb, A, B, method = stack_frames(ex, used, a1, cfg, cdir, "合成", progress, cancel)
    tick(f"合成 {len(used)}枚 method={method} combine={cfg.combine} scale={cfg.scale}")
    np.savez(cdir / "last_stack.npz", rgb=rgb, A=A, B=B, center=rc, radius=rad)
    if progress: progress("仕上げ", 0, 0)
    info = finish(rgb, A, B, rc, rad, _paths(src)[0], used, cfg, out)
    names = {r["name"] for r in used}
    for r in rows: r["used"] = r["name"] in names
    write_ranking(rows, out / "ranking.csv"); cfg.save(out / "settings.json")
    (out / "result.json").write_text(json.dumps(dict(version=VERSION, method=method, frames=[r["name"] for r in used], reference=best["name"], align_failed=lost, rotation_deg={r["name"]: round(float(np.degrees(al.theta_of(a["M"]))), 3) for r, a in zip(used, a1)}, focus_ratio=fr, focus=verdict(fr), seconds=time.time() - t0, **info), indent=1), encoding="utf8")
    tick(f"完了 -> {out}")
    return rgb, A, B


def finish(rgb, A, B, rc, rad, first, used, cfg, out):
    with rawpy.imread(str(first)) as r:
        wb = np.array(r.daylight_whitebalance[:3], float); xyz = r.rgb_xyz_matrix[:3].copy(); C = fin.cam_to_srgb(xyz); flip = r.sizes.flip
    wb /= wb[1]; s = cfg.scale; ctr, R = ((rc[0] + .5) * s - .5, (rc[1] + .5) * s - .5), rad * s
    lin = lambda z: np.einsum("ij,jhw->ihw", C, z * wb[:, None, None]).astype(np.float32)
    cam = rgb; rgb, A, B = lin(rgb), lin(A), lin(B)
    Y = np.array([.2126, .7152, .0722], np.float32); lum, la, lb = (np.einsum("i,ihw->hw", Y, z) for z in (rgb, A, B))
    white = float(np.percentile(lum[al.disk_mask(lum.shape, ctr, R)], 99.97)) * 1.15  # 全体に一律の倍率
    img, info = rgb, dict(white=white)
    if cfg.sharpen:
        fn = _fnumber(used[0]["exif"])
        px = pixel_of(used); sig = cfg.psf_sigma or fin.estimate_sigma(lum, ctr, R, s, fn, px)
        L, curve = fin.wiener(lum, la, lb, ctr, R, s, fn, sig, px, cfg.max_gain)
        chroma = np.stack([cv2.GaussianBlur(z, (0, 0), 1.2 * s) for z in rgb]); cl = np.einsum("i,ihw->hw", Y, chroma)
        img = np.where(cl > 15, chroma / np.maximum(cl, 15) * np.maximum(L, 0), rgb)
        info.update(psf_sigma=sig, fnumber=fn, pixel_um=px, curve=curve)
    rot = {3: 2, 5: 1, 6: 3}.get(flip, 0)
    o = lambda z: np.rot90(np.moveaxis(z, 0, -1) / white, rot).copy()
    meta = f"Syzyply v{VERSION} {len(used)} frames"
    fin.write_tiff(out / "stack_linear.tif", fin.to16(o(rgb)), False, meta + " linear sRGB primaries, unsharpened")
    img = np.maximum(img, 0) / white; k, neutral = np.ones(3), 1 / wb
    if cfg.white_balance == "moon":  # 全体に一律の倍率。月面の場所ごとの色の違いは残る
        m = al.disk_mask(lum.shape, ctr, R * .95); avg = np.array([z[m].mean() for z in img]); k = (Y @ avg) / avg
        img = img * k[:, None, None]; info["moon_wb"] = k.tolist()
        neutral = np.array([z[m].mean() for z in cam])
    # レタッチ用: シャープ化もコントラスト調整もしない
    fin.write_tiff(out / "retouch.tif", fin.to16(fin.srgb_encode(o(rgb * k[:, None, None]))), True, meta + " sRGB, unsharpened")
    fin.write_dng(out / "stack.dng", np.rot90(np.moveaxis(cam, 0, -1), rot), white, xyz, neutral, used[0]["exif"].get("Model", ""), meta + " linear DNG, unsharpened", used[0]["exif"].get("Make") or "SONY")
    if cfg.tone_gamma != 1:
        l0 = np.maximum(np.einsum("i,ihw->hw", Y, img), 1e-5); img = img * np.minimum(l0, 1) ** (cfg.tone_gamma - 1)
    f = fin.to16(fin.srgb_encode(np.rot90(np.moveaxis(img, 0, -1), rot).copy())); fin.write_tiff(out / "final.tif", f, True, meta); fin.write_png(out / "final.png", f)
    return info
