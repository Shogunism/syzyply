"""機種ごとの違いの吸収: 配列・ビット数・黒レベル・画素の大きさ・ノイズ・月の大きさ。"""
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from make_sample import CAMERAS, main as make_sample, write_raw  # noqa: E402
from syzyply import rawio  # noqa: E402
from syzyply.camera import crop_size, noise_model, pixel_pitch, profile  # noqa: E402
from syzyply.config import Config  # noqa: E402
from syzyply.pipeline import run  # noqa: E402


@pytest.fixture(scope="module")
def nikon(tmp_path_factory):
    return make_sample(tmp_path_factory.mktemp("nef"), 6, camera="nikon")[0]


def test_nikon_profile_is_measured(nikon, tmp_path):
    p = profile(nikon, Config(), tmp_path); g, _, iso = p["noise"]; assert iso == 100 and p["size"] > 2 * 742 + 16
    assert p["pixel_um"] == pytest.approx(3.9, abs=.03) and g * 2 == pytest.approx(1.1, rel=.15)  # 傾きは ISO100 相当で持つ
    assert profile(nikon, Config(), tmp_path) == p and profile(nikon, Config(pixel_um=4.2), tmp_path)["pixel_um"] == 4.2


def test_sony_profile_is_unchanged(tmp_path):
    src = make_sample(tmp_path / "a", 1)[0]; assert profile(src, Config(), tmp_path) == dict(size=1344, pixel_um=5.12, noise=(.655, 6.0, 250))


def test_nef_to_final(nikon, tmp_path):
    before = [p.read_bytes() for p in nikon]; run([nikon[0].parent], tmp_path / "出力", log=lambda *_: None); out = tmp_path / "出力"
    assert tifffile.imread(out / "final.tif").shape == (1728, 1728, 3) and [p.read_bytes() for p in nikon] == before
    with tifffile.TiffFile(out / "stack.dng") as t: tag = t.pages[0].tags; assert tag[271].value == "NIKON CORPORATION" and tag[50708].value == "NIKON D5300"


@pytest.mark.parametrize("pattern,shift", [((1, 0, 2, 1), (0, 1)), ((1, 2, 0, 1), (1, 0)), ((2, 1, 1, 0), (1, 1))])
def test_other_bayer_orders(tmp_path, pattern, shift):
    src = make_sample(tmp_path, 1)[0][0]; cfa = tifffile.imread(src); a = rawio.load_crop(src)
    moved = np.pad(cfa, ((shift[0], shift[0]), (shift[1], shift[1])), mode="reflect"); q = tmp_path / "x.NEF"; write_raw(q, moved, CAMERAS["nikon"], pattern, black=512)
    b = rawio.load_crop(q); assert np.array_equal(a.cfa, b.cfa) and b.origin == tuple(np.add(a.origin, shift)) and b.center == pytest.approx(a.center)


def test_12bit_is_scaled(tmp_path):
    src = make_sample(tmp_path, 1)[0][0]; q = tmp_path / "x.NEF"; write_raw(q, tifffile.imread(src) // 4, CAMERAS["nikon"], black=128, white=4095)
    a, b = rawio.load_crop(src), rawio.load_crop(q); assert b.black == 512 and abs(a.radius - b.radius) < .5 and abs(a.cfa.mean() - b.cfa.mean()) < 3


def test_small_raw_is_refused():
    class R: raw_image_visible = None; raw_pattern = None
    with pytest.raises(ValueError, match="縮小 RAW"): rawio._bayer(R())


def test_mixed_cameras_are_refused(nikon, tmp_path):
    s = make_sample(tmp_path / "a", 1)[0][0].rename(tmp_path / "Z.ARW")
    with pytest.raises(ValueError, match="違う機種"): run([*nikon[:1], s], tmp_path / "o", log=lambda *_: None)


def test_pitch_without_focal_length():
    n = lambda m, w: pixel_pitch(dict(Model=m, FocalLength="0", FocalLengthIn35mmFilm="0"), w)
    assert n("NIKON D5300", 6016) < 4 and n("NIKON D7500", 5568) == pytest.approx(4.2, abs=.05) and n("NIKON Z 6_2", 6048) == pytest.approx(5.9, abs=.1) and n("NIKON D500", 5568) < 4.3 and n("NIKON D850", 8256) == pytest.approx(4.35, abs=.05)
    assert crop_size(1140) == 1344 == crop_size(1310) and crop_size(1480) == 1728


def test_old_settings_become_automatic(tmp_path):
    f = tmp_path / "s.json"; f.write_text('{"pixel_um": 5.12, "noise_gain": 0.655}', encoding="utf8"); c = Config.load(f); assert c.pixel_um == c.noise_gain == 0
