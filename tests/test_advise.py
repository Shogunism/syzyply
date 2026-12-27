"""自動判断が、差のない時に乗り換えず、差のある時に正しい側を選ぶこと。"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from syzyply import advise as A, verify as V
from syzyply.config import Config
from tests.test_verify import TRUTH, pair

RAW = Path(__file__).resolve().parents[1] / "data/set2"


def test_rarely_switches_without_a_real_difference():
    """差のない比較 80 回。補正後の名目は 1 回あたり 0.7% なので、乗り換えはほぼ起きない。"""
    m = [V.measure(*pair(8, truth=TRUTH[:384, :384], seed=i)) for i in range(160)]
    assert sum(A.better(m[i], m[i + 80]) for i in range(80)) <= 3


def test_switches_to_the_truly_better_side_only():
    a, b = V.measure(*pair(8)), V.measure(*pair(12, seed=1)); soft = V.measure(*pair(8, truth=cv2.GaussianBlur(TRUTH, (0, 0), .8), seed=2))
    assert A.better(b, a) and not A.better(a, b) and A.better(a, soft) and not A.better(soft, a)


def test_noisy_but_sharp_looking_stack_is_not_preferred():
    """単純なシャープネス（勾配）なら勝ってしまう、ノイズの多い画像を選ばない。"""
    p, q = pair(1), pair(16, seed=4); grad = lambda z: float((cv2.Sobel(z.astype(np.float32), cv2.CV_32F, 1, 0) ** 2).mean())
    assert grad(p[0]) > grad(q[0]) and not A.better(V.measure(*p), V.measure(*q))


def test_better_snr_with_weaker_detail_is_not_chosen():
    """ノイズも細部も一緒に鈍らせた画像は、SNR が高くても選ばない。"""
    soft = V.measure(*[z * .8 for z in pair(16, seed=6)]); base = V.measure(*pair(8)); assert A.clearer(soft, base) and not A.better(soft, base)


def test_foreign_objects_are_found_without_false_alarms():
    r = np.random.default_rng(3); base = np.repeat(TRUTH[None], 14, 0) + r.normal(0, 40, (14, *TRUTH.shape)).astype(np.float32)
    seen = lambda q: A.foreign(A.robust_combine(q, "sigma"), q.mean(0)); assert seen(base) == 0
    line = np.zeros(TRUTH.shape, np.float32); cv2.line(line, (0, 100), (767, 500), 1.0, 4); base[5] += line * 600; assert seen(base) > 500


def test_too_few_frames_are_refused():
    with pytest.raises(ValueError, match="8 枚以上"): A.advise([dict(name=f"F{i}", reject=[], rank=i) for i in range(5)], Config())


@pytest.mark.skipif(not RAW.exists(), reason="実写 ARW がない環境")
def test_real_frames_and_manual_choice(tmp_path):
    src = sorted(RAW.glob("*.ARW"))[:9]; bad = src[0].stem
    best, res = A.run_auto(src, tmp_path / "o", Config(exclude=[bad], tone_gamma=1.2), log=lambda *_: None)
    best.validate(); assert best.exclude == [bad] and best.tone_gamma == 1.2 and [s["key"] for s in res["steps"]] == ["local", "method", "percent", "combine"] and 1.5 < res["vs_single"] < 8 ** .5 * 1.1
    done = json.loads((tmp_path / "o/result.json").read_text(encoding="utf8")); assert bad not in done["frames"] and len(done["frames"]) == res["frames"]
    assert json.loads((tmp_path / "o/advice.json").read_text(encoding="utf8"))["tips"] and Config.load(tmp_path / "o/settings.json") == best and not list((tmp_path / "o/cache").glob("advise.f32"))
