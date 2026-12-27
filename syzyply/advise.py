"""その写真に合う重ね方を、実測で選ぶ。

検証 (verify) と同じく 2 組に分けて独立に位置合わせし、「両方に共通して写った細部」÷「ノイズ」を比べる。
細部そのものが弱くなる候補は、比が良くても選ばない。標準の設定から出発し、はっきり良いと言える時だけ乗り換える。候補が多いほど偶然の勝ちが出やすいので、
比べる回数の分だけ判定を厳しくする（ボンフェローニ補正）。
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import t as student

from .config import Config
from .develop import green_linear
from .focus import verdict
from .pipeline import CHUNKS, _each, _init, _norm, rank, run, score_all
from .rawio import read_crop
from .stack import SITES, robust_combine
from .verify import SIDE, _apply, align_halves, base_maps, bend, measure, ratio, split

PERCENTS = (75, 50, 25)
TESTS = 7            # 局所補正 1 + 積み方 1 + 採用率 3 + 重み付け 1 + 外れ値除去 1
MIN_GAIN = 1.01      # 1% 未満の差は、確かでも乗り換えない
KEEP_SIGNAL = .97   # 細部の強さがこれより落ちる候補は選ばない
MIN_FRAMES = 8
MIN_SIGMA = 8        # 外れ値の判定に必要な、1 組あたりの枚数
NAMES = {"cfa": "生画素を直接", "linear": "線形デモザイク", "mean": "平均", "weighted": "品質で重み付け", "sigma": "外れ値を除いた平均"}


def _bounds(x, y):
    """x / y の比と、多重比較を補正した片側の下限。"""
    r = ratio(x, y); se = (np.log(r[2]) - np.log(r[0])) / 2.31
    return r[0], float(np.exp(np.log(r[0]) - student.ppf(1 - .05 / TESTS, 8) * se))


def clearer(new, old):
    """細部のSNRが、誤差では説明できないほど高いか。"""
    r, lo = _bounds(new, old); return lo > 1 and r >= MIN_GAIN


def better(new, old):
    """SNR が高くても、細部そのものが弱くなる（ぼける）なら乗り換えない。

    実写 191 枚の線形デモザイクは SNR が 1.05 倍でも細部の強さが 0.8 倍で、復元の増幅には上限があるため、
    仕上がりの細部は生画素を直接積む方式の 0.6〜0.85 倍に落ちた（周期 2.6〜5.7px）。
    """
    return clearer(new, old) and ratio(new, old, "signal")[0] >= KEEP_SIGNAL


def _stack(job):
    """条件ごとの (値x重み, 重み)。どの条件でも 1 フレームの補間は 1 回。"""
    items, rc0, link, sigma, conds = job; acc = np.zeros((len(conds), 2, 2, SIDE, SIDE), np.float32)
    for half, r, a, _ in items:
        want = [i for i, c in enumerate(conds) if r["name"] in c["w"]]
        if not want: continue
        c = read_crop(r["crop"]); px, py = base_maps(rc0, half, link); done = {}
        for i in want:
            k = conds[i]["local"], conds[i]["method"]
            if k not in done: done[k] = _sample(c, _norm(r), a, px, py, sigma, *k)
            w = conds[i]["w"][r["name"]]; acc[i, half, 0] += w * done[k][0]; acc[i, half, 1] += w * done[k][1]
    return acc


def _sample(c, norm, a, px, py, sigma, local, method):
    mx, my = _apply(a["M"], *(bend(px, py, a["shifts"], c.cfa.shape, sigma) if local else (px, py)))
    rm = lambda z: cv2.remap(z, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    if method == "linear": return rm(green_linear(c.cfa, c.black) * norm), 1.0
    m = np.zeros(c.cfa.shape, np.float32)
    for oy, ox in SITES[1]: m[oy::2, ox::2] = 1
    return rm((c.cfa.astype(np.float32) - c.black) * norm * m), rm(m)


def _to_cube(job):
    path, n, i, (half, r, a, _), rc0, link, sigma, local = job
    np.memmap(path, np.float32, "r+", shape=(n, SIDE, SIDE))[i] = _sample(read_crop(r["crop"]), _norm(r), a, *base_maps(rc0, half, link), sigma, local, "linear")[0]


def _robust(job):
    path, n, halves, y0, y1 = job; q = np.array(np.memmap(path, np.float32, "r", shape=(n, SIDE, SIDE))[:, y0:y1])
    return y0, [(robust_combine(q[h], "sigma"), q[h].mean(0)) for h in halves]


def foreign(robust, mean):
    """人工衛星・飛行機・鳥などの跡の画素数。外れ値を除くと、周囲のばらつきを大きく超えて明るさが変わる場所を数える。

    細い線は細部のSNRをほとんど下げないのに、仕上がりでは目立つので、SNR とは別に調べる。
    """
    d = cv2.GaussianBlur((mean - robust).astype(np.float32), (0, 0), 2); d -= np.median(d); s = 1.4826 * float(np.median(np.abs(d))) + 1e-6
    k, _, st, _ = cv2.connectedComponentsWithStats((np.abs(d) > np.maximum(8 * s, .01 * float(np.median(mean)))).astype(np.uint8), connectivity=8)
    return int(sum(a for a in st[1:, cv2.CC_STAT_AREA] if a >= 60))


def advise(rows, cfg=None, cache="cache", log=print, progress=None, cancel=None):
    """rows は rank() 済み。手動の採用・除外は守る。戻り値は (おすすめの Config, 説明)。"""
    cfg = cfg or Config(); cdir = Path(cache); keep = set(cfg.include) - set(cfg.exclude)
    pool = sorted((r for r in rows if (not r["reject"] or r["name"] in keep) and r["name"] not in cfg.exclude), key=lambda r: r["rank"])
    if len(pool) < MIN_FRAMES: raise ValueError(f"自動判断には使えるフレームが {MIN_FRAMES} 枚以上必要です（今は {len(pool)}枚）")
    H = split(pool)
    with ProcessPoolExecutor(cfg.workers, initializer=_init) as ex:
        items, rc0, link, cc = align_halves(ex, H, cfg, cdir, progress, cancel); good = {r["name"] for _, r, *_ in items}
        lost = sorted(r["name"] for h in H for r in h if r["name"] not in good); H = [[r for r in h if r["name"] in good] for h in H]; n = sum(map(len, H)); m = min(map(len, H))

        def pick(p):  # 本番と同じく、上位 p% と手動で採用したもの
            return [r for h in H for i, r in enumerate(h) if i < max(1, round(len(h) * p / 100)) or r["name"] in keep]

        def cond(rs, local, method, weighted=False):
            s = np.array([r["score"] for r in rs]); w = np.clip(s - s.min() + .5, .5, None) if weighted else np.ones(len(rs))
            return dict(w={r["name"]: float(v) for r, v in zip(rs, w / w.mean())}, local=local, method=method)

        def test(conds, stage):
            jobs = [(items[i::CHUNKS], rc0, link, cfg.field_sigma, conds) for i in range(CHUNKS) if items[i::CHUNKS]]
            acc = sum(_each(ex, _stack, jobs, stage, progress, cancel)); d = acc[:, :, 1]
            return [measure(z[0], z[1]) for z in acc[:, :, 0] / np.where(np.abs(d) < .05, .05, d)]

        steps = []
        def step(key, title, old, new, chosen, tried):
            """tried: [(名前, 測定値)]。old は今の設定。"""
            steps.append(dict(key=key, title=title, choice=chosen, changed=chosen != old,
                              tried=[dict(name=t, ratio=_bounds(x, new)[0], signal=ratio(x, new, "signal")[0], sure=clearer(x, new) or clearer(new, x)) for t, x in tried]))

        every = pick(100); method = "cfa" if n >= 40 else "linear"; other = "linear" if method == "cfa" else "cfa"
        half = [r for h in H for r in (h[i] for i in np.random.default_rng(0).choice(len(h), len(h) // 2, replace=False))]
        base, flat, alt, flat_alt, few, one = test([cond(every, True, method), cond(every, False, method), cond(every, True, other), cond(every, False, other), cond(half, True, method), cond([h[0] for h in H], True, "linear")], "自動判断 1/3 位置合わせと積み方")
        local = not better(flat, base); step("local", "局所補正", "使う", base, "使う" if local else "使わない", [("使わない", flat)])
        cur, x = (base, alt) if local else (flat, flat_alt); old = method; prev = cur
        if better(x, cur): method, cur = other, x
        step("method", "積み方", NAMES[old], prev, NAMES[method], [(NAMES[other], x)])

        ps = [p for p in PERCENTS if round(m * p / 100) >= 2]
        got = test([cond(pick(p), local, method) for p in ps] + [cond(every, local, method, True)], "自動判断 2/3 採用率"); prev, pct = cur, 100
        wins = [(ratio(g, prev)[0], p, g) for p, g in zip(ps, got) if better(g, prev)]
        if wins: _, pct, cur = max(wins, key=lambda q: q[0])
        name = lambda p: "全部使う" if p == 100 else f"上位 {p}%"
        step("percent", "採用率", name(100), prev, name(pct), [(name(p), g) for p, g in zip(ps, got)])

        combine, prev, tried, marks = "mean", cur, [], 0
        if pct == 100: tried.append(("weighted", got[-1]))
        else: tried.append(("weighted", test([cond(pick(pct), local, method, True)], "自動判断 2/3 重み付け")[0]))
        chosen = {r["name"] for r in pick(pct)}; its = [q for q in items if q[1]["name"] in chosen]; side = [[i for i, q in enumerate(its) if q[0] == h] for h in (0, 1)]
        if min(map(len, side)) >= MIN_SIGMA:
            path = str(cdir / "advise.f32"); k = len(its); np.memmap(path, np.float32, "w+", shape=(k, SIDE, SIDE)).flush()
            try:
                _each(ex, _to_cube, [(path, k, i, q, rc0, link, cfg.field_sigma, local) for i, q in enumerate(its)], "自動判断 3/3 外れ値の除去", progress, cancel)
                z, avg = np.zeros((2, 2, SIDE, SIDE), np.float32)
                for y0, f in _each(ex, _robust, [(path, k, side, y, min(y + 48, SIDE)) for y in range(0, SIDE, 48)], "自動判断 3/3 外れ値の除去", progress, cancel):
                    for h in (0, 1): z[h, y0:y0 + f[h][0].shape[0]], avg[h, y0:y0 + f[h][0].shape[0]] = f[h]
            finally:
                os.remove(path)
            tried.append(("sigma", measure(*z))); marks = sum(foreign(z[h], avg[h]) for h in (0, 1))
        wins = [(ratio(g, prev)[0], c, g) for c, g in tried if better(g, prev)]
        if wins: _, combine, cur = max(wins, key=lambda q: q[0])
        if marks: combine, cur = "sigma", tried[-1][1]
        if combine == "sigma": method = "linear"
        step("combine", "合成方法", NAMES["mean"], prev, NAMES[combine], [(NAMES[c], g) for c, g in tried])

    best = replace(cfg, top_percent=float(pct), top_count=0, local_align=local, method=method, combine=combine)
    used = [r for r in rank([dict(r) for r in rows], best) if r["used"]]
    gain1 = ratio(cur, one)[0] * 2 ** .5  # one は 2 枚の平均として測っているため、1 枚あたりに直す
    grow = ratio(base, few)[0]; fr = float(np.nanmedian([r["focus_ratio"] for r in used]))
    res = dict(frames=len(used), config={k: v for k, v in asdict(best).items() if k in ("top_percent", "local_align", "method", "combine")}, steps=steps,
               vs_default=ratio(cur, base), vs_single=gain1, doubling=grow, focus=fr, limit_px=cur["limit_px"], link_cc=cc, foreign_px=marks, lost=lost)
    res["changed"] = any(s["changed"] for s in steps); res["tips"] = tips(res)
    for line in lines(res): log("  " + line)
    return best, res


def tips(res):
    """次に撮る時のための提案。測った値から言えることだけを書く。"""
    out = []
    if res["lost"]: out.append(f"{len(res['lost'])}枚は月の位置合わせができないため、測定から外しました（合成でも自動で外れます）: {'、'.join(res['lost'][:5])}{' など' if len(res['lost']) > 5 else ''}")
    if res["foreign_px"]: out.append("月面を横切る光跡や影のような異物を見つけたため、外れ値を除く方法を選びました")
    if res["config"]["top_percent"] < 100: out.append("質の低い写真が混ざっていて、絞るほうが良い素材でした。次は枚数よりも、1枚ごとの質を上げるほうが有望です")
    elif res["doubling"] > 1.05: out.append(f"枚数を倍にした効果は {res['doubling']:.2f}倍でした。同じ条件でさらに多く撮れば、もっと良くなる見込みです")
    else: out.append(f"枚数を倍にしても、細部のSNRは {res['doubling']:.2f}倍にとどまりました。枚数を増やすより、ピントや大気の良い時を選ぶほうが有望です")
    v = verdict(res["focus"])
    if v in ("やや甘い", "ピンぼけ"): out.append(f"月の縁のぼけ幅は理想の {res['focus']:.2f}倍（{v}）。ピント・大気・ブレのどれが原因かは分かりません")
    return out


def headline(res):
    if res["foreign_px"]: return f"異物の跡を取り除く重ね方を選びました（細部のSNRは標準の {res['vs_default'][0]:.2f}倍、1枚の {res['vs_single']:.1f}倍）"
    return (f"標準より良い重ね方が見つかりました。細部のSNRは標準の {res['vs_default'][0]:.2f}倍です" if res["changed"] else "標準の設定が最適でした。はっきり上回る重ね方はありませんでした") + f"（1枚の {res['vs_single']:.1f}倍）"


def lines(res):
    out = [headline(res)]
    for s in res["steps"]:
        out.append(f"[{'変更' if s['changed'] else '標準'}] {s['title']}: {s['choice']}（" + "、".join(f"{t['name']} {t['ratio']:.2f}倍{'' if t['sure'] else '・差なし'}{'・ただし細部が弱い' if t['ratio'] > 1 and t['sure'] and t['signal'] < KEEP_SIGNAL else ''}" for t in s["tried"]) + "）")
    return out + ["[提案] " + t for t in res["tips"]]


def save(res, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); (out / "advice.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")
    return out / "advice.json"


def run_auto(src, out, cfg=None, cache=None, log=print, progress=None, cancel=None, only_advise=False):
    cfg = cfg or Config(); cdir = Path(cache or Path(out) / "cache"); rows = score_all(src, cfg, cdir, log, progress, cancel)
    best, res = advise(rows, cfg, cdir, log, progress, cancel); save(res, out)
    if not only_advise: run(src, out, best, cdir, log, progress, cancel)
    return best, res
