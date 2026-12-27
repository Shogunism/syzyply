"""画面を固めないための裏方スレッド。"""
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from ..pipeline import Cancelled


def to_qimage(a):
    """表示専用の 8bit 画像。保存されるデータには使わない。"""
    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    if a.ndim == 2:
        return QImage(a.data, w, h, w, QImage.Format_Grayscale8).copy()
    return QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def view8(green, white=1500.0):
    """全フレーム共通の固定トーン。フレームごとの明るさ調整はしない。"""
    return (np.clip(green / white, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


class Job(QThread):
    """fn(log, progress, cancel) を実行する。"""
    progress = Signal(str, int, int)
    log = Signal(str)
    done = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn, self.cancel = fn, threading.Event()

    def run(self):
        try:
            r = self.fn(self.log.emit, self.progress.emit, self.cancel)
        except Cancelled:
            self.cancelled.emit()
        except (ValueError, FileNotFoundError, RuntimeError, OSError) as e:
            self.failed.emit(str(e))
        except Exception as e:
            self.log.emit(traceback.format_exc())
            self.failed.emit(f"{type(e).__name__}: {e}")
        else:
            self.done.emit(r)


class Thumbs(QThread):
    ready = Signal(str, QImage)
    SIZE = 132

    def __init__(self, items, flip=True, parent=None):
        super().__init__(parent)
        self.items, self.stop = items, threading.Event()

    def _one(self, it):
        if self.stop.is_set():
            return
        name, crop = it
        try:
            with np.load(crop) as d:
                g = d["cfa"][0::2, 1::2].astype(np.float32) - float(d["black"])
        except (OSError, ValueError, KeyError):
            return
        g = cv2.resize(g, (self.SIZE, self.SIZE), interpolation=cv2.INTER_AREA)[::-1, ::-1]
        self.ready.emit(name, to_qimage(view8(g)))

    def run(self):
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(self._one, self.items))
