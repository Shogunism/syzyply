"""写真がなくても試せるように、合成した月の RAW を作る（中身は DNG、名前は .ARW）。

python scripts/make_sample.py <出力フォルダ> [枚数]
"""
import struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, tifffile
from syzyply.synth import make_frame

SIZE, R, BLACK = 1344, 565, 512
MATRIX = [.746, -.2365, -.0588, -.5687, 1.3442, .2474, -.0624, .1156, .6584]
COLOR = {(0, 0): .45, (0, 1): 1, (1, 0): 1, (1, 1): .6}  # RGGB の感度


def truth(seed=0):
    """クレーターと海のある円盤。緑のリニア値。"""
    rng = np.random.default_rng(seed); n = lambda s, a: (lambda z: a * z / z.std())(cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), s))
    m = 700 + n(90, 90) + n(12, 45) + n(3, 30) + n(1.3, 25)
    for _ in range(260):
        y, x = rng.uniform(100, SIZE - 100, 2); r = rng.uniform(3, 26); c = (int(x), int(y)); cv2.circle(m, c, int(r), float(rng.uniform(450, 650)), -1, cv2.LINE_AA); cv2.circle(m, c, int(r), float(rng.uniform(800, 1100)), 2, cv2.LINE_AA)
    y, x = np.mgrid[:SIZE, :SIZE]; d = R + .5 - np.hypot(y - SIZE / 2, x - SIZE / 2)
    return cv2.GaussianBlur((m * np.clip(d, 0, 1)).astype(np.float32), (0, 0), .5)


def write_raw(path, cfa):
    rat = lambda a: [int(q) for x in a for q in (round(x * 10000), 10000)]
    tags = [(33421, 3, 2, (2, 2), True), (33422, 1, 4, bytes([0, 1, 1, 2]), True), (50706, 1, 4, bytes([1, 4, 0, 0]), True), (50707, 1, 4, bytes([1, 1, 0, 0]), True),
            (50708, 2, None, "Sony ILCE-7M4", True), (50714, 3, 1, BLACK, True), (50717, 3, 1, 16383, True), (50721, 10, 9, rat(MATRIX), True), (50728, 5, 3, rat([.45, 1, .6]), True),
            (50778, 3, 1, 21, True), (271, 2, None, "SONY", True), (272, 2, None, "ILCE-7M4", True)]
    save = lambda at: tifffile.imwrite(path, cfa, photometric=32803, metadata=None, byteorder="<", extratags=tags + [(34666, 4, 1, at, True)])
    save(1); at = path.stat().st_size; at += at % 2; save(at)  # 撮影情報 (Exif) は末尾に足し、その位置を書いておく
    ifd = [(33434, 5, 1, (1, 320)), (33437, 5, 1, (63, 10)), (34855, 3, 1, 250), (37386, 5, 1, (600, 1))]; data = at + 2 + 12 * len(ifd) + 4; head, tail = struct.pack("<H", len(ifd)), b""
    for tag, kind, n, v in ifd:
        if kind == 5: head += struct.pack("<HHII", tag, kind, n, data + len(tail)); tail += struct.pack("<II", *v)
        else: head += struct.pack("<HHIHH", tag, kind, n, v, 0)
    raw = bytearray(path.read_bytes()); i = raw.rindex(struct.pack("<HHI", 34666, 4, 1)); raw[i:i + 2] = struct.pack("<H", 34665)  # tifffile は 34665 を書かせないので後から直す
    path.write_bytes(bytes(raw).ljust(at, b"\0") + head + bytes(4) + tail)


def main(out, count=12, seed=0):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); T = truth(seed); rng = np.random.default_rng(seed + 1); paths = []
    for i in range(count):
        g, _ = make_frame(T, (SIZE / 2, SIZE / 2), rng, theta=np.radians(rng.uniform(-3, 3)), dy=rng.uniform(-9, 9), dx=rng.uniform(-9, 9), blur=(.35 + .04 * i, .35, 0.0), noise=0)
        full = np.zeros((2000, 3000), np.float32); y0, x0 = (2 * int(v) for v in rng.integers(20, 300, 2)); full[y0:y0 + SIZE, x0:x0 + SIZE] = np.maximum(g, 0)
        for (a, b), k in COLOR.items(): full[a::2, b::2] *= k
        full += rng.normal(0, 1, full.shape) * np.sqrt(full * .655 + 6); p = out / f"SAMPLE{i:02d}.ARW"; write_raw(p, np.clip(np.round(full + BLACK), 0, 16383).astype(np.uint16)); paths.append(p)
    return paths, T


if __name__ == "__main__": print(len(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)[0]), "枚を作りました")
