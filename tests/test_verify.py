"""効果の検証そのものを、正解の分かっているデータで検証する。"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from syzyply import verify as V

RAW = Path(__file__).resolve().parents[1] / "data/set2"
RNG = np.random.default_rng(1)
TRUTH = cv2.GaussianBlur(RNG.normal(0, 1, (768, 768)), (0, 0), 1.3).astype(np.float32) * 120 + 700


def pair(n, sigma=40.0, truth=TRUTH, seed=0):
    """n 枚ずつ平均した独立な 2 組。"""
    r = np.random.default_rng(seed); return [truth + r.normal(0, sigma / n ** .5, truth.shape) for _ in (0, 1)]


@pytest.mark.parametrize("n", [1, 4, 25])
def test_measured_snr_matches_known_truth(n):
    f, S, _ = V.spectra(TRUTH, TRUTH); known = V.summarize(f, S, np.full(len(f), 40.0 ** 2 / (2 * n)))
    got = V.measure(*pair(n)); assert abs(got["snr"] / known["snr"] - 1) < .05 and abs(got["limit_px"] / known["limit_px"] - 1) < .06


def test_single_frame_is_counted_as_one_frame():
    a, b = pair(1); assert abs(V.measure(a, b, 2)["snr"] / V.measure(a, b, 1)["snr"] - 2 ** .5) < 1e-6


def test_false_alarm_rate_is_about_5_percent():
    """差のない比較を 80 回行い、「差あり」と言う割合が名目の 5% から大きく外れないこと。"""
    m = [V.measure(*pair(8, truth=TRUTH[:384, :384], seed=i)) for i in range(160)]
    alarms = sum(V.judge(V.ratio(m[i], m[i + 80])) != "差なし" for i in range(80)); assert alarms <= 10, alarms


def test_small_real_difference_is_called_small():
    assert V.judge((1.03, 1.01, 1.05)) == "わずかに有効" and V.judge((1.2, 1.1, 1.3)) == "有効" and V.judge((1.2, .9, 1.6)) == "差なし" and V.judge((.8, .7, .9)) == "逆効果"


def test_blur_and_noise_are_not_confused():
    base = V.measure(*pair(8)); soft = V.measure(*pair(8, truth=cv2.GaussianBlur(TRUTH, (0, 0), .8), seed=3)); noisy = V.measure(*pair(2, seed=5))
    assert V.ratio(soft, base, "signal")[2] < .9 and V.judge(V.ratio(soft, base)) == "逆効果"
    s = V.ratio(noisy, base, "signal"); assert .97 < s[0] < 1.03 and V.ratio(noisy, base)[2] < .6


def test_pure_noise_has_no_resolution():
    r = V.measure(*pair(8, truth=np.zeros_like(TRUTH))); assert r["snr"] < .2 and r["limit_px"] > 20


def rows(n, used):
    return [dict(name=f"F{i}", rank=i + 1, reject=[] if i < n - 2 else ["ぼけ"], used=i < used) for i in range(n)]


def test_plan_controls_are_fair():
    H, C = V.plan(rows(42, 40)); c = {x["key"]: x for x in C}; names = [[r["name"] for r in h] for h in H]
    assert not set(names[0]) & set(names[1]) and "F41" not in sum(names, [])  # 2 組は重ならず、除外分も入らない
    ranks = [np.mean([r["rank"] for r in h]) for h in H]; assert abs(ranks[0] - ranks[1]) < 1
    assert len({c[k]["frames"] for k in ("top", "bottom", "rand0", "rand4")}) == 1 and c["full"]["names"] == c["rough"]["names"]
    assert all(set(x["names"][h]) <= set(names[h]) for x in C for h in (0, 1))
    with pytest.raises(ValueError): V.plan(rows(5, 3))


@pytest.mark.skipif(not RAW.exists(), reason="実写 ARW がない環境")
def test_real_frames_end_to_end(tmp_path):
    src = sorted(RAW.glob("*.ARW"))[:8]; res, pics = V.run_verify(src, tmp_path / "o", log=lambda *_: None); c = res["conditions"]; f = {x["key"]: x for x in res["findings"]}
    assert f["stack"]["verdict"] == "有効" and f["null"]["verdict"] == "正常" and 2 < f["stack"]["ratio"][0] < 8 ** .5 * 1.1 and c["full"]["limit_px"] < c["n1"]["limit_px"]
    assert json.loads((tmp_path / "o/verify.json").read_text(encoding="utf8"))["findings"] and (tmp_path / "o/verify.png").stat().st_size > 1e5 and pics["single"].shape == (V.SIDE, V.SIDE)
