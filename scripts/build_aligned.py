"""アフィン+局所補正済みの緑画像をメモリマップに保存し、ピントの合った107枚で基準を作る。"""
import time
from concurrent.futures import ProcessPoolExecutor
from common import *
from syzyply.align import *
N = len(NAMES); SH = (N, 1344, 1344); P = str(ROOT / "cache/aligned.f32")

def run(i):
    al = np.load(ROOT / "cache/align_affine.npz"); g, c = load_green(NAMES[i])
    w = warp_local(g, al["M"][i], shift_field(al["shifts"][i], g.shape, 30.0))
    w *= 700 / w[disk_mask(w.shape, al["center"], R * .9)].mean()   # 透明度の補正（全体に一律の倍率だけ）
    np.memmap(P, np.float32, "r+", shape=SH)[i] = w

if __name__ == "__main__":
    t = time.time(); np.memmap(P, np.float32, "w+", shape=SH).flush()
    with ProcessPoolExecutor(7) as ex: list(ex.map(run, range(N)))
    a = np.memmap(P, np.float32, "r", shape=SH); acc = np.zeros(SH[1:])
    for i in range(23, N): acc += a[i]
    np.save(ROOT / "cache/ref_sharp.npy", (acc / (N - 23)).astype(np.float32)); print(f"{time.time()-t:.0f}s")
