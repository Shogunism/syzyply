import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QToolTip, QWidget
from ..focus import verdict

SURFACE, PANEL, LINE = "#191919", "#222222", "#3a3a3a"
TEXT, MUTED, USED, UNUSED = "#efefef", "#9c9c9c", "#338ced", "#6f6f6f"


class ImageView(QGraphicsView):
    """ホイールで拡大、ドラッグで移動。moved で他の画面と表示位置を同期できる。"""
    moved = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsPixmapItem()
        self.item.setTransformationMode(Qt.SmoothTransformation)
        self.scene().addItem(self.item)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#0c0c0c"))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumSize(200, 200)
        self.fitted, self._quiet = True, False
        self.horizontalScrollBar().valueChanged.connect(self._notify)
        self.verticalScrollBar().valueChanged.connect(self._notify)

    def set_image(self, qimg):
        first = self.item.pixmap().isNull() or self.item.pixmap().size() != qimg.size()
        self.item.setPixmap(QPixmap.fromImage(qimg))
        if first:
            r = self.item.boundingRect()
            # 端の細部も画面中央へ持ってこられるよう余白を付ける
            self.setSceneRect(r.adjusted(-r.width() / 2, -r.height() / 2, r.width() / 2, r.height() / 2))
            if self.fitted:
                self.fit()

    def clear(self):
        self.item.setPixmap(QPixmap())

    def fit(self):
        if self.item.pixmap().isNull():
            return
        self.fitted = True
        self._quiet = True
        self.fitInView(self.item, Qt.KeepAspectRatio)
        self._quiet = False
        self._notify()

    def fit_quiet(self):
        self.fitted = self._quiet = True
        self.fitInView(self.item, Qt.KeepAspectRatio)
        self._quiet = False

    def zoom_to(self, z):
        c = self.mapToScene(self.viewport().rect().center())
        self.fitted = False
        self._quiet = True
        self.resetTransform(); self.scale(z, z); self.centerOn(c)
        self._quiet = False
        self._notify()

    def state(self):
        w = max(self.item.pixmap().width(), 1)
        c = self.mapToScene(self.viewport().rect().center())
        # 出力倍率の違う画像同士でも同じ月面を映すため、画像幅に対する比で渡す
        return self.transform().m11() * w, c.x() / w, c.y() / w, self.fitted

    def apply(self, st):
        w = self.item.pixmap().width()
        if not w:
            return
        self._quiet = True
        self.fitted = st[3]
        z = st[0] / w
        self.resetTransform(); self.scale(z, z); self.centerOn(QPointF(st[1] * w, st[2] * w))
        self._quiet = False

    def _notify(self, *_):
        if not self._quiet:
            self.moved.emit(self.state())

    def wheelEvent(self, e):
        z = self.transform().m11()
        f = 1.2 ** (e.angleDelta().y() / 120)
        if .05 < z * f < 24:
            self.fitted = False
            self._quiet = True
            self.scale(f, f)
            self._quiet = False
            self._notify()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.fitted:
            self.fit()


class ScoreChart(QWidget):
    """順位と総合スコア。採用=青、不採用=灰、除外は下の帯に x で示す。"""
    picked = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows, self.sel, self.hover = [], None, None
        self.setMouseTracking(True)
        self.setMinimumHeight(190)
        self.setAccessibleName("品質スコアのグラフ")

    def set_rows(self, rows):
        self.rows = rows
        self.update()

    def select(self, name):
        self.sel = name
        self.update()

    def _geom(self):
        r = QRectF(self.rect()).adjusted(52, 30, -14, -40)
        ok = [q["score"] for q in self.rows if not q["reject"]] or [0, 1]
        lo, hi = min(ok), max(ok)
        pad = (hi - lo) * .08 or .5
        return r, lo - pad, hi + pad

    def _pt(self, i, q, g):
        r, lo, hi = g
        x = r.left() + (i + .5) / max(len(self.rows), 1) * r.width()
        return QPointF(x, r.bottom() + 11 if q["reject"] else r.bottom() - (q["score"] - lo) / (hi - lo) * r.height())

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(SURFACE))
        if not self.rows:
            p.setPen(QColor(MUTED)); p.drawText(self.rect(), Qt.AlignCenter, "評価すると、ここに品質スコアが表示されます")
            return
        g = self._geom(); r, lo, hi = g
        step = next((s for s in (.1, .25, .5, 1, 2, 5, 10) if (hi - lo) / s <= 5), 20)
        for v in np.arange(np.ceil(lo / step) * step, hi, step):
            y = r.bottom() - (v - lo) / (hi - lo) * r.height()
            p.setPen(QPen(QColor("#2c2c2c"), 1)); p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor(MUTED)); p.drawText(QRectF(0, y - 9, r.left() - 8, 18), Qt.AlignRight | Qt.AlignVCenter, f"{v:g}")
        p.setPen(QPen(QColor(LINE), 1)); p.drawLine(r.bottomLeft(), r.bottomRight())
        n = len(self.rows)
        rad = min(4.0, max(2.5, r.width() / n * .42))
        for i, q in enumerate(self.rows):
            c = self._pt(i, q, g)
            col = QColor(USED if q["used"] else UNUSED)
            if q["reject"]:
                p.setPen(QPen(col, 1.5)); p.drawLine(c + QPointF(-3, -3), c + QPointF(3, 3)); p.drawLine(c + QPointF(-3, 3), c + QPointF(3, -3))
            else:
                p.setPen(Qt.NoPen); p.setBrush(col); p.drawEllipse(c, rad, rad)
            if q["name"] == self.sel or i == self.hover:
                p.setBrush(Qt.NoBrush); p.setPen(QPen(QColor(TEXT), 2)); p.drawEllipse(c, rad + 3, rad + 3)
        if any(q["reject"] for q in self.rows):
            p.setPen(QColor(MUTED)); p.drawText(QRectF(0, r.bottom() + 2, r.left() - 8, 18), Qt.AlignRight | Qt.AlignVCenter, "除外")
        p.setPen(QColor(MUTED)); p.drawText(QRectF(r.left(), r.bottom() + 20, r.width(), 18), Qt.AlignCenter, f"順位（1 〜 {n}）")
        p.setPen(QColor(TEXT)); p.drawText(QPointF(12, 19), "総合スコア")
        x = r.right() - 170
        for lab, col in (("採用", USED), ("不採用", UNUSED)):
            p.setPen(Qt.NoPen); p.setBrush(QColor(col)); p.drawEllipse(QPointF(x, 14), 4, 4)
            p.setPen(QColor(MUTED)); p.drawText(QPointF(x + 9, 19), lab); x += 80

    def _near(self, pos):
        if not self.rows:
            return None
        r = self._geom()[0]
        i = int((pos.x() - r.left()) / r.width() * len(self.rows))
        return i if 0 <= i < len(self.rows) else None

    def mouseMoveEvent(self, e):
        i = self._near(e.position())
        if i != self.hover:
            self.hover = i; self.update()
        if i is not None:
            q = self.rows[i]
            st = "除外: " + "・".join(q["reject"]) if q["reject"] and not q["used"] else "採用" if q["used"] else "不採用"
            QToolTip.showText(e.globalPosition().toPoint(), f"{q['rank']}位  {q['name']}\nスコア {q['score']:.2f}\n{st}", self)

    def leaveEvent(self, _):
        self.hover = None; self.update()

    def mousePressEvent(self, e):
        i = self._near(e.position())
        if i is not None:
            self.picked.emit(self.rows[i]["name"])


METRICS = [("tenengrad", "Tenengrad ★"), ("bandpower", "帯域パワー ★"), ("laplacian", "Laplacian"), ("brenner", "Brenner"), ("rms_contrast", "局所コントラスト"),
           ("helmli_mean", "Helmli"), ("helmli_smooth", "Helmli 平滑"), ("mfgs", "MFGS"), ("mfgs_smooth", "MFGS 平滑")]


GOOD, BAD = "#5fcf80", "#ff7d72"
MARK = {1: " ▲", 0: "", -1: " ▼"}  # 色だけに頼らない
UNGRADED = {"mfgs", "mfgs_smooth"}  # 実写 215 枚で、鮮明さと逆向き、または差がほとんど出なかった指標


def tint(g):
    return QColor(GOOD if g > 0 else BAD)


def focus_grade(ratio):
    return {"良好": 1, "ピンぼけ": -1}.get(verdict(ratio), 0)


def verdict_grade(v):
    """検証の判定の良し悪し。"""
    if v in ("有効", "わずかに有効", "鮮明になった", "わずかに鮮明", "正常"): return 1
    return -1 if "逆効果" in v or "ぼけ" in v or v == "要注意" else 0


class RankModel(QAbstractTableModel):
    toggled = Signal(str, bool)
    HEAD = ["採用", "順位", "フレーム", "総合スコア", "ぼけ比", "判定"] + [m[1] for m in METRICS]
    TIPS = {3: "★ の指標を標準化して平均した値。大きいほど鮮明", 4: "月の縁のぼけ幅 ÷ 完全に合焦した場合の計算値。1 に近いほど良い\n▲ 緑: 良好（1.3 未満）　▼ 赤: ピンぼけ（2.0 以上）",
            5: "自動の除外理由。チェックを入れれば手動で採用できる"}
    REL = "\n▲ 緑: 読み込んだ中の上位 25%　▼ 赤: 下位 25%（自動で除外されたものは基準に含めない）"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []; self.cut = {}

    def _cuts(self, rows):
        ref = [r for r in rows if not r["reject"]]; self.cut = {}
        if len(ref) < 4: return  # 少なすぎて上位・下位に意味がない
        for c in (3, *(6 + k for k, m in enumerate(METRICS) if m[0] not in UNGRADED)):
            v = [self._value(r, c) for r in ref]; lo, hi = np.percentile(v, [25, 75])
            if hi > lo: self.cut[c] = lo, hi

    def grade(self, r, c):
        """1: 良い / 0: どちらでもない / -1: 悪い"""
        if c == 4: return focus_grade(r["focus_ratio"])
        if c == 5: return -1 if r["reject"] else 0
        if c not in self.cut: return 0
        v = self._value(r, c); lo, hi = self.cut[c]; return 1 if v >= hi else -1 if v <= lo else 0

    def set_rows(self, rows):
        self._cuts(rows)
        same = [r["name"] for r in rows] == [r["name"] for r in self.rows]
        if same:
            self.rows = rows
            if rows:
                self.dataChanged.emit(self.index(0, 0), self.index(len(rows) - 1, len(self.HEAD) - 1))
        else:
            self.beginResetModel(); self.rows = rows; self.endResetModel()

    def rowCount(self, p=QModelIndex()):
        return 0 if p.isValid() else len(self.rows)

    def columnCount(self, p=QModelIndex()):
        return 0 if p.isValid() else len(self.HEAD)

    def headerData(self, s, o, role=Qt.DisplayRole):
        if o == Qt.Horizontal:
            if role == Qt.DisplayRole: return self.HEAD[s]
            if role == Qt.ToolTipRole:
                if s >= 6 and METRICS[s - 6][0] in UNGRADED: return "参考値。値の大小が鮮明さと対応しないため、色を付けていない"
                t = self.TIPS.get(s, "大きいほど鮮明。総合スコアに使用" if "★" in self.HEAD[s] else "大きいほど鮮明" if s >= 6 else ""); return (t + (self.REL if s == 3 or s >= 6 else "")) or None

    def flags(self, i):
        f = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        return f | Qt.ItemIsUserCheckable if i.column() == 0 else f

    def _value(self, r, c):
        if c == 0: return int(r["used"])
        if c == 1: return r["rank"]
        if c == 2: return r["name"]
        if c == 3: return r["score"]
        if c == 4: return r["focus_ratio"]
        if c == 5: return "・".join(r["reject"])
        return r["metrics"][METRICS[c - 6][0]]

    def data(self, i, role=Qt.DisplayRole):
        if not i.isValid():
            return None
        r, c = self.rows[i.row()], i.column()
        v = self._value(r, c)
        if role == Qt.CheckStateRole and c == 0: return Qt.Checked if r["used"] else Qt.Unchecked
        if role == Qt.UserRole: return v
        if role == Qt.DisplayRole and c:
            k = MARK[self.grade(r, c)] if c != 5 else ""
            if c in (3, 4): return f"{v:.2f}{k}"
            return ((f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}") if isinstance(v, float) else v if isinstance(v, str) else str(v)) + k
        if role == Qt.TextAlignmentRole and c not in (0, 2, 5): return int(Qt.AlignRight | Qt.AlignVCenter)
        if role == Qt.ForegroundRole:
            g = self.grade(r, c)
            if g: return tint(g)
            if not r["used"]: return QColor(MUTED)

    def setData(self, i, v, role=Qt.EditRole):
        if role == Qt.CheckStateRole and i.column() == 0:
            self.toggled.emit(self.rows[i.row()]["name"], Qt.CheckState(v) == Qt.Checked)
            return True
        return False


class SnrChart(QWidget):
    """細かさごとの SNR。1 の線を下回った所から先は、本物の模様として読めない。"""
    SERIES = [("full", USED, "スタック"), ("n1", "#e76624", "ベスト 1枚"), ("null", "#8a8a8a", "陰性対照")]

    def __init__(self, parent=None):
        super().__init__(parent); self.res = None; self.hover = None; self.setMouseTracking(True); self.setMinimumHeight(210); self.setAccessibleName("細かさごとのSNRのグラフ")

    def set_result(self, res):
        self.res = res; self.hover = None
        if res: self.f = np.array(res["freq"]); self.y = {k: np.sqrt(np.maximum(np.array(res["conditions"][k]["S"]) / np.maximum(res["conditions"][k]["N"], 1e-12), 1e-6)) for k, *_ in self.SERIES}
        self.update()

    def _xy(self, r, f, y):
        return QPointF(r.left() + (f - .02) / .48 * r.width(), r.bottom() - (np.log10(np.clip(y, .03, 1000)) + 1.523) / 4.523 * r.height())

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing); p.fillRect(self.rect(), QColor(SURFACE)); r = QRectF(self.rect()).adjusted(52, 30, -14, -42)
        if not self.res: p.setPen(QColor(MUTED)); p.drawText(self.rect(), Qt.AlignCenter, "検証すると、細かさごとのSNRが表示されます"); return
        for v in (.1, 1, 10, 100, 1000):
            a = self._xy(r, .02, v); b = self._xy(r, .5, v); p.setPen(QPen(QColor("#9c9c9c" if v == 1 else "#2c2c2c"), 1, Qt.DashLine if v == 1 else Qt.SolidLine)); p.drawLine(a, b)
            p.setPen(QColor(MUTED)); p.drawText(QRectF(0, a.y() - 9, r.left() - 8, 18), Qt.AlignRight | Qt.AlignVCenter, f"{v:g}")
        p.drawText(QRectF(r.right() - 120, self._xy(r, .5, 1).y() - 19, 118, 18), Qt.AlignRight, "信号 = ノイズ")
        for per in (20, 10, 8, 5, 4, 3, 2): x = self._xy(r, 1 / per, 1).x(); p.drawText(QRectF(x - 20, r.bottom() + 4, 40, 16), Qt.AlignCenter, str(per))
        p.drawText(QRectF(r.left(), r.bottom() + 21, r.width(), 18), Qt.AlignCenter, "模様の周期 [px]（右ほど細かい）")
        m = np.flatnonzero(self.f > .02)
        for k, col, _n in self.SERIES: p.setPen(QPen(QColor(col), 2)); p.drawPolyline([self._xy(r, self.f[i], self.y[k][i]) for i in m])
        if self.hover is not None: x = self._xy(r, self.f[self.hover], 1).x(); p.setPen(QPen(QColor(MUTED), 1)); p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        p.setPen(QColor(TEXT)); p.drawText(QPointF(12, 19), "SNR"); x = r.right() - 290
        for k, col, n in self.SERIES: p.setPen(QPen(QColor(col), 2)); p.drawLine(QPointF(x, 14), QPointF(x + 14, 14)); p.setPen(QColor(MUTED)); p.drawText(QPointF(x + 20, 19), n); x += 98

    def mouseMoveEvent(self, e):
        if not self.res: return
        r = QRectF(self.rect()).adjusted(52, 30, -14, -42); f = .02 + (e.position().x() - r.left()) / r.width() * .48
        self.hover = int(np.argmin(np.abs(self.f - f))) if .02 <= f <= .5 else None; self.update()
        if self.hover is not None: i = self.hover; QToolTip.showText(e.globalPosition().toPoint(), f"周期 {1 / self.f[i]:.1f} px\n" + "\n".join(f"{n}: {self.y[k][i]:.2f}" for k, _, n in self.SERIES), self)

    def leaveEvent(self, _):
        self.hover = None; self.update()
