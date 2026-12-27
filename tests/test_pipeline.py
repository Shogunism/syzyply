import hashlib
from pathlib import Path
import numpy as np, pytest, tifffile
from syzyply.config import Config
from syzyply.finish import limb_distance, wiener
from syzyply.focus import ideal_sigma, verdict
from syzyply.pipeline import _paths, rank, run
from syzyply.stack import frame_contribution, robust_combine

RAW = Path(__file__).resolve().parents[1] / "data/set2"
I = np.array([[1, 0, 0], [0, 1, 0.0]])


def rows(n=20, blurred=3):
    out = []
    for i in range(n):
        b = 10.0 if i < blurred else 80.0 + i
        out.append(dict(name=f"F{i:02d}", ok=True, mean=700.0, clipped=0.0, metrics=dict(bandpower=b, tenengrad=b * 200)))
    return out


def test_rank_rejects_blurred_and_respects_manual_choice():
    r = rank(rows(), Config(top_count=5, include=["F00"], exclude=["F19"]))
    used = {q["name"] for q in r if q["used"]}
    assert used == {"F18", "F17", "F16", "F15", "F14", "F00"}
    assert [q["name"] for q in r if q["reject"]] and all(q["reject"] == ["ぼけ"] for q in r if q["name"] in ("F00", "F01", "F02"))
    with pytest.raises(ValueError): rank(rows(), Config(exclude=["NOPE"]))


def test_config_roundtrip_and_validation(tmp_path):
    c = Config(top_percent=30, exclude=["A"]); c.save(tmp_path / "s.json"); assert Config.load(tmp_path / "s.json") == c
    with pytest.raises(ValueError): Config(method="cfa", combine="median").validate()


def test_robust_combine_rejects_outlier():
    cube = np.random.default_rng(0).normal(100, 1, (30, 8, 8)).astype(np.float32); cube[4] = 5000
    for m in ("sigma", "median"): assert abs(robust_combine(cube, m) - 100).max() < 2


def test_cfa_stack_of_flat_field_is_flat():
    rng = np.random.default_rng(1); num = den = 0
    for _ in range(40):
        M = I.copy(); M[:, 2] = rng.uniform(-3, 3, 2); v, w = frame_contribution(np.full((64, 64), 50, np.float32), 0, M, None, "cfa"); num = num + v; den = den + w
    assert np.allclose((num / den)[8:-8, 8:-8], 50, atol=.01)


def test_wiener_sharpens_without_limb_overshoot():
    import cv2
    y, x = np.mgrid[:400, :400]; d = np.hypot(y - 200, x - 200); rng = np.random.default_rng(2)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (400, 400)).astype(np.float32), (0, 0), 1.5) * 200
    t = np.where(d < 150, 700 + tex, 0).astype(np.float32); b = cv2.GaussianBlur(t, (0, 0), 1.2)
    A, B = (b + rng.normal(0, 2, b.shape).astype(np.float32) for _ in (0, 1))
    o, _ = wiener((A + B) / 2, A, B, (200, 200), 150, 1, 6.3, 1.1, 5.12, 6); m = d < 130
    assert np.std((o - t)[m]) < .75 * np.std((b - t)[m])
    ring = (d > 146) & (d < 158); assert o[ring].max() < 1.1 * t[m].max() and o[d > 165].max() < 20


def test_focus_reference_increases_with_fnumber():
    assert ideal_sigma(6.3) < ideal_sigma(14.0) and verdict(1.1) == "良好" and verdict(4.6) == "ピンぼけ"


@pytest.mark.skipif(not RAW.exists(), reason="実写 ARW がない環境")
def test_end_to_end_resume_reproducible_and_source_untouched(tmp_path):
    src = _paths(RAW)[:4]; h = lambda: [hashlib.sha256(p.read_bytes()).hexdigest() for p in src]; before = h(); cfg = Config(workers=2)
    log = []; run(src, tmp_path / "a", cfg, tmp_path / "c", log.append); cached = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "c").glob("DSC*")}
    # 中断を模して一部のキャッシュを消し、保存した設定から再実行する
    gone = sorted((tmp_path / "c").glob(src[1].stem + "*"))[0]; gone.unlink()
    run(src, tmp_path / "b", Config.load(tmp_path / "a/settings.json"), tmp_path / "c", log.append)
    now = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "c").glob("DSC*")}
    kept = [n for n in cached if n in now and not n.startswith(src[1].stem)]
    assert kept and all(now[n] == cached[n] for n in kept) and gone.exists()
    x, y = (tifffile.imread(tmp_path / d / "final.tif") for d in "ab")
    assert x.dtype == np.uint16 and np.array_equal(x, y) and h() == before
    with pytest.raises(ValueError): run(src, RAW, cfg, tmp_path / "c")


def test_duplicate_files_are_counted_once():
    r = rows(); r.append(dict(r[-1], name="F19 - コピー"))
    for q in r: q["digest"] = q["name"][:3]
    out = {q["name"]: q for q in rank(r, Config())}
    assert out["F19"]["used"] and not out["F19 - コピー"]["used"] and "重複" in out["F19 - コピー"]["reject"]


@pytest.mark.parametrize("cy,cx,ok", [(570, 575, True), (4100, 6440, True), (300, 3000, False)])
def test_crop_near_frame_edge(monkeypatch, cy, cx, ok):
    from types import SimpleNamespace as NS
    from syzyply import rawio
    y, x = np.mgrid[:4688, :7028]; v = np.where((y - cy) ** 2 + (x - cx) ** 2 < 563 ** 2, 1212, 512).astype(np.uint16)
    v[0::2, 1::2] += 1  # 緑1の位置に印を付け、ベイヤー位相の維持を確かめる
    class Fake(NS):
        def __enter__(s): return s
        def __exit__(s, *a): pass
    monkeypatch.setattr(rawio.rawpy, "imread", lambda p: Fake(raw_image_visible=v, raw_pattern=np.array([[0, 1], [3, 2]]), black_level_per_channel=[512] * 4, white_level=16383, color_desc=b"RGBG", raw_type=0, rgb_xyz_matrix=np.eye(4, 3), sizes=NS(width=7028)))
    if not ok:
        with pytest.raises(ValueError): rawio.load_crop("x")
        return
    c = rawio.load_crop("x"); g = c.cfa.astype(int)
    assert c.cfa.shape == (1344, 1344) and abs(c.origin[0] + c.center[0] - cy) < 1.5 and g[672, 673] - g[672, 672] == 1


def test_dng_keeps_values_and_white_balance(tmp_path):
    """別の実装 (LibRaw) で開き、黒・白・露出・ホワイトバランス・行列が書いた通りに読めること。"""
    import rawpy
    from syzyply.finish import write_dng
    M = np.array([[.746, -.2365, -.0588], [-.5687, 1.3442, .2474], [-.0624, .1156, .6584]]); wb = np.array([2.4, 1, 1.7])
    cam = np.random.default_rng(0).uniform(-5, 900, (200, 300, 3)).astype(np.float32); cam[0, 0] = 1300
    write_dng(tmp_path / "あ.dng", cam, 1000.0, M, 1 / wb, "ILCE-7M4", "t")
    with open(tmp_path / "あ.dng", "rb") as f, rawpy.imread(f) as r:
        assert r.sizes.raw_height == 200 and r.sizes.raw_width == 300
        got = (r.raw_image[..., :3].astype(float) - 1024) / (65535 - 1024) * 1300; assert abs(got - cam).max() < .02
        w = np.array(r.camera_whitebalance[:3]); assert np.allclose(w / w[1], wb, rtol=1e-3); assert np.allclose(r.rgb_xyz_matrix[:3], M, atol=2e-3)
