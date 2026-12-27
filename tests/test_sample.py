"""写真を置けない環境 (GitHub Actions など) でも、RAW の読み込みから書き出しまでを通して確かめる。"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from make_sample import SIZE, main as make_sample  # noqa: E402
from syzyply.advise import run_auto  # noqa: E402
from syzyply.rawio import load_crop, read_exif  # noqa: E402


def test_synthetic_raw_to_final(tmp_path):
    src, truth = make_sample(tmp_path / "写真 サンプル", 10); before = [p.read_bytes() for p in src]
    c, ex = load_crop(src[0]), read_exif(src[0]); assert abs(c.radius - 565) < 2 and c.black == 512 and ex["Model"] == "ILCE-7M4" and ex["FNumber"] == "63/10"
    _, res = run_auto(src, tmp_path / "出力", log=lambda *_: None); out = tmp_path / "出力"; assert res["frames"] == 10 and 2 < res["vs_single"] < 10 ** .5 * 1.15 and not res["foreign_px"]
    assert json.loads((out / "result.json").read_text(encoding="utf8"))["focus"] in ("良好", "やや甘い") and all((out / f).stat().st_size > 1e5 for f in ("final.tif", "final.png", "retouch.tif", "stack.dng"))
    # 正解の月と比べ、1 枚よりスタックの細部のほうが近いこと
    band = lambda z: cv2.GaussianBlur(z, (0, 0), .9) - cv2.GaussianBlur(z, (0, 0), 1.8)
    ref = truth; from syzyply.develop import green_linear
    def score(img, center):
        """正解の位置と角度に合わせてから、中央の細部の相関を測る。"""
        from syzyply import align as al
        M, _ = al.register(ref, img.astype(np.float32), (SIZE / 2, SIZE / 2), center, 565); M, _ = al.register_affine(ref, img.astype(np.float32), M, (SIZE / 2, SIZE / 2), 565); s = slice(350, 1000)
        return float(np.corrcoef(band(al.warp(img.astype(np.float32), M))[s, s].ravel(), band(ref)[s, s].ravel())[0, 1])
    st = tifffile.imread(out / "stack_linear.tif")[..., 1].astype(np.float32) / 65535 * 1000
    one, many = score(green_linear(c.cfa, c.black), c.center), score(st, c.center); assert 1 - many < .5 * (1 - one), (one, many)  # 正解との食い違いが半分以下になる
    assert [p.read_bytes() for p in src] == before
