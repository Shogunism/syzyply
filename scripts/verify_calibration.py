"""効果の検証の誤判定率。差のない比較で「差あり」と言う割合と、既知の差を見つける割合。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from concurrent.futures import ProcessPoolExecutor


def one(seed):
    from syzyply import verify as V
    from tests.test_verify import TRUTH
    r = np.random.default_rng(seed); p = lambda n: V.measure(*[TRUTH + r.normal(0, 40 / n ** .5, TRUTH.shape) for _ in (0, 1)])
    a, b, c = p(8), p(8), p(8 * 1.05 ** 2)
    return [V.ratio(a, b), V.ratio(a, b, "signal"), V.ratio(c, a)]


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex: q = np.array(list(ex.map(one, range(1000, 1400), chunksize=10)))
    miss = ((q[:, :, 1] > 1) | (q[:, :, 2] < 1)).mean(0)
    print(f"400回: 差がない場合の誤判定 SNR {miss[0]:.1%} / 細部の強さ {miss[1]:.1%}、SNR 1.05倍の検出率 {miss[2]:.1%}（推定値の中央 {np.median(q[:, 2, 0]):.3f}）")
