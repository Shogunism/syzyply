"""assets/logo.svg から syzyply/gui/syzyply.ico と packaging/syzyply.icns（Mac 用）を作る。"""
import io, os
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PIL import Image
from PySide6.QtCore import QBuffer, QRectF
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ROOT = Path(__file__).resolve().parents[1]; SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def draw(r, n):
    q = QImage(n, n, QImage.Format_ARGB32); q.fill(0); p = QPainter(q); p.setRenderHint(QPainter.Antialiasing)
    r.render(p, QRectF(0, 0, n, n)); p.end()
    b = QBuffer(); b.open(QBuffer.ReadWrite); q.save(b, "PNG"); return Image.open(io.BytesIO(bytes(b.data()))).convert("RGBA")


if __name__ == "__main__":
    app = QGuiApplication([]); r = QSvgRenderer(str(ROOT / "assets/logo.svg")); assert r.isValid()
    ims = [draw(r, n) for n in SIZES]
    ims[-1].save(ROOT / "syzyply/gui/syzyply.ico", sizes=[(n, n) for n in SIZES], append_images=ims[:-1])
    big = Image.new("RGBA", (1024, 1024)); big.paste(draw(r, 824), (100, 100)); big.save(ROOT / "packaging/syzyply.icns")  # Mac のアイコンは周りに余白を置く
