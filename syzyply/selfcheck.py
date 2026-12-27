"""配布した実行ファイルに必要な部品がそろっているかを、写真なしで確かめる。"""
import os, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def _child(n):
    import cv2, exifread, numpy, rawpy, scipy.fft, scipy.ndimage, tifffile  # noqa: F401
    return n * n, os.getpid()


def selfcheck():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    with ProcessPoolExecutor(2) as ex: r = list(ex.map(_child, range(4)))
    assert [a for a, _ in r] == [0, 1, 4, 9] and os.getpid() not in {p for _, p in r}
    print("並列処理: OK")
    import rawpy
    assert not (rawpy.flags["DEMOSAIC_PACK_GPL2"] or rawpy.flags["DEMOSAIC_PACK_GPL3"]); print("LibRaw", rawpy.libraw_version, ": OK")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    with tempfile.TemporaryDirectory() as t:
        f = Figure(); FigureCanvasAgg(f); f.add_subplot().plot([1, 2]); f.savefig(Path(t) / "a.png"); assert (Path(t) / "a.png").stat().st_size
    print("図の出力: OK")
    from .gui.app import Main, make_app
    app = make_app(); w = Main(); w.show(); app.processEvents()
    if sys.platform != "darwin": assert not app.windowIcon().isNull() and app.windowIcon().availableSizes()
    w.close(); print("画面: OK")
    return 0
