"""写真がなくても試せるように、合成した月の RAW を作る（中身は DNG、名前は .ARW / .NEF）。

python scripts/make_sample.py <出力フォルダ> [枚数] [sony|nikon]
"""
import struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, tifffile
from syzyply.synth import make_frame

SIZE, R = 1344, 565
CAMERAS = {
    "sony": dict(make="SONY", model="ILCE-7M4", name="Sony ILCE-7M4", ext=".ARW", black=512, noise=(.655, 6), iso=250, f=(600, 0), size=SIZE, r=R, shape=(2000, 3000),
                 matrix=[.746, -.2365, -.0588, -.5687, 1.3442, .2474, -.0624, .1156, .6584]),
    # APS-C で画素が細かく、同じレンズでも月が大きく写る。ノイズの出方も違う
    "nikon": dict(make="NIKON CORPORATION", model="NIKON D5300", name="NIKON D5300", ext=".NEF", black=600, noise=(1.1, 9), iso=200, f=(600, 900), size=1728, r=742, shape=(4016, 6016),
                  matrix=[.6988, -.1384, -.0714, -.5631, 1.341, .2447, -.1485, .2204, .7318])}
COLOR = {(0, 0): .45, (0, 1): 1, (1, 0): 1, (1, 1): .6}  # RGGB の感度


def truth(seed=0, SIZE=SIZE, R=R):
    """クレーターと海のある円盤。緑のリニア値。"""
    rng = np.random.default_rng(seed); n = lambda s, a: (lambda z: a * z / z.std())(cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), s))
    m = 700 + n(90, 90) + n(12, 45) + n(3, 30) + n(1.3, 25)
    for _ in range(260):
        y, x = rng.uniform(100, SIZE - 100, 2); r = rng.uniform(3, 26); c = (int(x), int(y)); cv2.circle(m, c, int(r), float(rng.uniform(450, 650)), -1, cv2.LINE_AA); cv2.circle(m, c, int(r), float(rng.uniform(800, 1100)), 2, cv2.LINE_AA)
    y, x = np.mgrid[:SIZE, :SIZE]; d = R + .5 - np.hypot(y - SIZE / 2, x - SIZE / 2)
    return cv2.GaussianBlur((m * np.clip(d, 0, 1)).astype(np.float32), (0, 0), .5)


def write_raw(path, cfa, cam=CAMERAS["sony"], pattern=(0, 1, 1, 2), black=None, white=16383):
    rat = lambda a: [int(q) for x in a for q in (round(x * 10000), 10000)]
    tags = [(33421, 3, 2, (2, 2), True), (33422, 1, 4, bytes(pattern), True), (50706, 1, 4, bytes([1, 4, 0, 0]), True), (50707, 1, 4, bytes([1, 1, 0, 0]), True),
            (50708, 2, None, cam["name"], True), (50714, 3, 1, cam["black"] if black is None else black, True), (50717, 3, 1, white, True), (50721, 10, 9, rat(cam["matrix"]), True), (50728, 5, 3, rat([.45, 1, .6]), True),
            (50778, 3, 1, 21, True), (271, 2, None, cam["make"], True), (272, 2, None, cam["model"], True)]
    save = lambda at: tifffile.imwrite(path, cfa, photometric=32803, metadata=None, byteorder="<", extratags=tags + [(34666, 4, 1, at, True)])
    save(1); at = path.stat().st_size; at += at % 2; save(at)  # 撮影情報 (Exif) は末尾に足し、その位置を書いておく
    ifd = [(33434, 5, 1, (1, 320)), (33437, 5, 1, (63, 10)), (34855, 3, 1, cam["iso"]), (37386, 5, 1, (cam["f"][0], 1))] + ([(41989, 3, 1, cam["f"][1])] if cam["f"][1] else []); data = at + 2 + 12 * len(ifd) + 4; head, tail = struct.pack("<H", len(ifd)), b""
    for tag, kind, n, v in ifd:
        if kind == 5: head += struct.pack("<HHII", tag, kind, n, data + len(tail)); tail += struct.pack("<II", *v)
        else: head += struct.pack("<HHIHH", tag, kind, n, v, 0)
    raw = bytearray(path.read_bytes()); i = raw.rindex(struct.pack("<HHI", 34666, 4, 1)); raw[i:i + 2] = struct.pack("<H", 34665)  # tifffile は 34665 を書かせないので後から直す
    path.write_bytes(bytes(raw).ljust(at, b"\0") + head + bytes(4) + tail)


def main(out, count=12, seed=0, camera="sony"):
    cam = CAMERAS[camera]; SIZE, (gain, read) = cam["size"], cam["noise"]
    out = Path(out); out.mkdir(parents=True, exist_ok=True); T = truth(seed, SIZE, cam["r"]); rng = np.random.default_rng(seed + 1); paths = []
    for i in range(count):
        g, _ = make_frame(T, (SIZE / 2, SIZE / 2), rng, theta=np.radians(rng.uniform(-3, 3)), dy=rng.uniform(-9, 9), dx=rng.uniform(-9, 9), blur=(.35 + .04 * i, .35, 0.0), noise=0)
        full = np.zeros(cam["shape"], np.float32); y0, x0 = (2 * int(v) for v in rng.integers(20, 300, 2)); full[y0:y0 + SIZE, x0:x0 + SIZE] = np.maximum(g, 0)
        for (a, b), k in COLOR.items(): full[a::2, b::2] *= k
        full += rng.normal(0, 1, full.shape) * np.sqrt(full * gain + read); p = out / f"SAMPLE{i:02d}{cam['ext']}"; write_raw(p, np.clip(np.round(full + cam["black"]), 0, 16383).astype(np.uint16), cam); paths.append(p)
    return paths, T


if __name__ == "__main__": print(len(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12, camera=(sys.argv[3:] or ["sony"])[0])[0]), "枚を作りました")
