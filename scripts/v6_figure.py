"""V6 比較図。上段=未処理、下段=ノイズ量を揃えてシャープ化。"""
from common import *
z = np.load(ROOT / "cache/stacks.npz"); g = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
filt = lambda a, k: g(a, .5) + k * (g(a, .5) - g(a, 1.8))
nz = green_linear(np.random.default_rng(0).normal(0, np.sqrt(GAIN_VAR * 700 + READ_VAR), (512, 512)).astype(np.float32))
TARGET = 6.0
def gain(n):
    ks = np.arange(0, 12, .1); s = np.array([filt(nz, k).std() for k in ks]) / np.sqrt(n); ok = ks[s <= TARGET]
    return ok[-1] if len(ok) else 0.0
tags = [("top05", 5), ("top10", 11), ("top30", 32), ("top50", 54), ("top100", 107), ("all130", 130)]
view = lambda a: np.clip((a - 300) / 900 * 255, 0, 255).astype(np.uint8)
cells = []
for t, n in tags:
    k = gain(n); col = []
    for lab, im in ((t, z[t].astype(np.float32)), (f"{t} k={k:.1f}", filt(z[t].astype(np.float32), k))):
        p = view(im[500:760, 640:900])
        p = cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC); cv2.putText(p, lab, (8, 24), 0, .7, 255, 2); col.append(p)
    cells.append(np.vstack(col)); print(t, n, "k", round(k, 1))
cv2.imwrite(str(ROOT / "reports/v6_compare_a.png"), np.hstack(cells[:3])); cv2.imwrite(str(ROOT / "reports/v6_compare_b.png"), np.hstack(cells[3:]))
f = view(filt(z["top50"].astype(np.float32), gain(54))); cv2.imwrite(str(ROOT / "reports/v6_top50_sharpened_preview.png"), f)
