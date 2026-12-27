import copy
import json
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PySide6.QtCore import QSize, QSortFilterProxyModel, Qt, QTimer
from PySide6.QtGui import QIcon, QImage, QPalette, QColor, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QRadioButton, QSlider, QSpinBox, QSplitter, QTableView, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from .. import __version__
from ..advise import NAMES, advise, headline as advice_headline, lines as advice_lines, save as save_advice
from ..align import shift_field, warp_local
from ..config import Config
from ..develop import green_linear
from ..finish import srgb_encode
from ..focus import verdict
from ..pipeline import _paths, rank, run, score_all
from ..rawio import RAW_EXTS, read_crop
from ..verify import crop_views, headline, save_report, verify
from .widgets import MARK, MUTED, ImageView, RankModel, ScoreChart, SnrChart, focus_grade, tint, verdict_grade
from .worker import Job, Thumbs, to_qimage, view8

METHOD = {"cfa": "生画素を直接", "linear": "線形"}
COMBINE = {"mean": "平均", "weighted": "重み付け", "sigma": "外れ値除去", "median": "中央値"}
EXPORT = {"仕上げ済み TIFF 16bit (*.tif)": "final.tif", "レタッチ用 TIFF 16bit・シャープ化前 (*.tif)": "retouch.tif", "レタッチ用 DNG・ホワイトバランス調整可 (*.dng)": "stack.dng",
          "仕上げ済み PNG 16bit (*.png)": "final.png", "リニア TIFF 16bit・シャープ化前 (*.linear.tif)": "stack_linear.tif"}
ADVICE = "採用率・積み方・補正・合成方法を写真ごとに測って選びます。初回は200枚で3分前後かかります。"
BATCH = (5, 10, 20, 30, 50, 100)
STYLE = """
* { font-family: 'Yu Gothic UI', 'Meiryo UI', 'Hiragino Sans'; font-size: 13px; }
QMainWindow, QWidget { background: #222222; color: #efefef; }
QTabWidget::pane { border: 0; border-top: 1px solid #3a3a3a; }
QTabBar::tab { padding: 9px 22px; color: #9c9c9c; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #efefef; border-bottom: 2px solid #338ced; }
QPushButton { background: #333333; border: 1px solid #4a4a4a; border-radius: 4px; padding: 6px 14px; }
QPushButton:hover { background: #3d3d3d; } QPushButton:focus { border-color: #338ced; }
QPushButton:disabled { color: #6f6f6f; background: #282828; border-color: #333333; }
QPushButton[primary="true"] { background: #1f6fc9; border-color: #1f6fc9; } QPushButton[primary="true"]:hover { background: #257de0; }
QPushButton[primary="true"]:disabled { background: #2a3a4c; border-color: #2a3a4c; color: #7d8a98; }
QLineEdit, QPlainTextEdit, QListWidget, QTableView { background: #191919; border: 1px solid #3a3a3a; border-radius: 3px; }
QLineEdit { padding: 4px 6px; min-height: 20px; }
QRadioButton::indicator { width: 10px; height: 10px; border: 2px solid #9c9c9c; border-radius: 7px; background: #191919; }
QRadioButton::indicator:checked { border-color: #338ced; background: #338ced; }
QRadioButton::indicator:focus { border-color: #efefef; }
QListWidget::item:selected, QTableView::item:selected { background: #24435f; color: #efefef; }
QHeaderView::section { background: #2a2a2a; color: #c8c8c8; border: 0; border-right: 1px solid #3a3a3a; padding: 6px 8px; }
QGroupBox { border: 0; border-top: 1px solid #3a3a3a; margin-top: 18px; padding-top: 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 0; color: #c8c8c8; }
QProgressBar { background: #191919; border: 1px solid #3a3a3a; border-radius: 3px; text-align: center; min-height: 18px; }
QProgressBar::chunk { background: #1f6fc9; }
QToolTip { background: #333333; color: #efefef; border: 1px solid #4a4a4a; padding: 4px; }
"""


def button(text, fn, primary=False, tip=None):
    b = QPushButton(text); b.clicked.connect(lambda: fn())
    if primary: b.setProperty("primary", True)
    if tip: b.setToolTip(tip)
    return b


def note(text=""):
    l = QLabel(text); l.setWordWrap(True); l.setStyleSheet(f"color:{MUTED}"); return l


def row(*ws, stretch=True):
    h = QHBoxLayout()
    for w in ws: h.addWidget(w)
    if stretch: h.addStretch(1)
    return h


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Syzyply {__version__}"); self.resize(1360, 860); self.setAcceptDrops(True)
        self.cfg, self.src, self.rows, self.job, self.thumbs = Config(), [], [], None, None
        self.include, self.exclude, self.current, self.align = set(), set(), None, None
        self.results, self.thumb_items = {}, {}
        self.tabs = QTabWidget(); self.setCentralWidget(QWidget())
        for t, w in (("1  読み込み", self._load_tab()), ("2  品質評価", self._quality_tab()), ("3  スタック", self._stack_tab()), ("4  比較・保存", self._compare_tab()), ("5  効果の検証", self._verify_tab())):
            self.tabs.addTab(w, t)
        self.stage, self.bar = QLabel("RAW（ARW / NEF）の入ったフォルダを追加してください"), QProgressBar()
        self.bar.setRange(0, 1); self.bar.setTextVisible(False); self.bar.setFixedWidth(360)
        self.stop = button("中断", self.cancel, tip="終わったフレームは残るので、次は続きから始まります")
        v = QVBoxLayout(self.centralWidget()); v.setContentsMargins(12, 8, 12, 10); v.addWidget(self.tabs, 1)
        h = QHBoxLayout(); h.addWidget(self.stage, 1); h.addWidget(self.bar); h.addWidget(self.stop); v.addLayout(h)
        self.blink = QTimer(self); self.blink.setInterval(500); self.blink.timeout.connect(self._blink)
        self._sync_enabled()

    # ---- 1 読み込み
    def _load_tab(self):
        w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 12, 0, 6)
        left = QWidget(); left.setFixedWidth(340); v = QVBoxLayout(left); v.setContentsMargins(0, 0, 10, 0)
        v.addWidget(QLabel("入力（フォルダのドロップも可）"))
        self.src_list = QListWidget(); self.src_list.setMaximumHeight(130); self.src_list.setSelectionMode(QAbstractItemView.ExtendedSelection); v.addWidget(self.src_list)
        self.b_folder, self.b_files, self.b_remove = button("フォルダを追加", self.add_folder), button("ファイルを追加", self.add_files), button("外す", self.remove_src)
        v.addLayout(row(self.b_folder, self.b_files, self.b_remove))
        v.addSpacing(8); v.addWidget(QLabel("出力先"))
        self.out = QLineEdit(); self.out.setPlaceholderText("結果と作業データを置くフォルダ")
        self.b_out = button("選ぶ", self.pick_out); hh = QHBoxLayout(); hh.addWidget(self.out, 1); hh.addWidget(self.b_out); v.addLayout(hh)
        v.addWidget(note("元の RAW は読み取るだけで、変更しません。作業データは 200 枚で約 2GB です。"))
        self.b_score = button("読み込んで評価", self.start_score, True); v.addSpacing(6); v.addWidget(self.b_score)
        g = QGroupBox("撮影情報"); f = QFormLayout(g); self.info = {}
        for k in ("枚数", "カメラ", "レンズ", "焦点距離", "露出", "撮影時刻", "ピント"):
            self.info[k] = QLabel("-"); self.info[k].setWordWrap(True); f.addRow(k, self.info[k])
        v.addWidget(g); v.addStretch(1)
        self.grid = QListWidget(); self.grid.setViewMode(QListWidget.IconMode); self.grid.setIconSize(QSize(132, 132)); self.grid.setGridSize(QSize(152, 172))
        self.grid.setResizeMode(QListWidget.Adjust); self.grid.setMovement(QListWidget.Static); self.grid.setUniformItemSizes(True)
        self.grid.currentItemChanged.connect(lambda i, _: i and self.select(i.data(Qt.UserRole)))
        self.grid.itemDoubleClicked.connect(lambda _: self.tabs.setCurrentIndex(1))
        h.addWidget(left); h.addWidget(self.grid, 1)
        return w

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "RAW（ARW / NEF）の入ったフォルダ")
        if d: self.add_src([d])

    def add_files(self):
        self.add_src(QFileDialog.getOpenFileNames(self, "RAW ファイル", "", "RAW (*.arw *.ARW *.nef *.NEF)")[0])

    def add_src(self, paths):
        bad = []
        for p in map(Path, paths):
            if p.resolve() in [q.resolve() for q in self.src]: continue
            if p.is_dir() and any(q.suffix.lower() in RAW_EXTS for q in p.iterdir()) or p.is_file() and p.suffix.lower() in RAW_EXTS: self.src.append(p)
            else: bad.append(p.name)
        if bad: self.error("RAW（ARW / NEF）が見つからないため追加しませんでした: " + "、".join(bad))
        self._src_changed()

    def remove_src(self):
        gone = {i.row() for i in self.src_list.selectedIndexes()}
        self.src = [p for i, p in enumerate(self.src) if i not in gone]; self._src_changed()

    def _src_changed(self):
        self.src_list.clear(); self.src_list.addItems([str(p) for p in self.src])
        if self.src and not self.out.text(): self.out.setText(str(Path.home() / "Pictures" / "Syzyply"))
        # 入力が変わったら古い評価は使わせない
        self._set_rows([]); self.include.clear(); self.exclude.clear(); self.info["枚数"].setText("-")
        if self.src:
            try: n = len(_paths(self.src)); self.info["枚数"].setText(f"{n}枚（未評価）"); self.stage.setText(f"{n}枚の RAW があります。「読み込んで評価」を押してください")
            except (ValueError, OSError) as e: self.error(str(e))
        self._sync_enabled()

    def pick_out(self):
        d = QFileDialog.getExistingDirectory(self, "出力先")
        if d: self.out.setText(d)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and not self.job: e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_src([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    def base(self):
        t = self.out.text().strip()
        if not t: raise ValueError("出力先を指定してください")
        p = Path(t)
        if not p.is_absolute(): raise ValueError("出力先はドライブ名から始まる場所を指定してください")
        if p.resolve() in {q.resolve().parent for q in _paths(self.src)}: raise ValueError("出力先は入力フォルダと別にしてください")
        return p

    def start_score(self):
        try: base = self.base()
        except (ValueError, OSError) as e: return self.error(str(e))
        src, cfg = list(self.src), copy.deepcopy(self.cfg)
        self._start(lambda log, prog, stop: score_all(src, cfg, base / "cache", log, prog, stop), self._scored)

    def _scored(self, rows):
        names = {r["name"] for r in rows}; self.include &= names; self.exclude &= names
        self._set_rows(rows); ex = [r["exif"] for r in rows]
        def uniq(k, f=str):
            s = sorted({f(e[k]) for e in ex if e.get(k)}); return "不明" if not s else s[0] if len(s) == 1 else f"混在: {', '.join(s[:4])}"
        def fnum(v): a, _, b = v.partition("/"); return f"F{float(a) / float(b or 1):g}"
        total = len(_paths(self.src)); self.info["枚数"].setText(f"{total}枚" + (f"（読み込み失敗 {total - len(rows)}枚）" if total > len(rows) else ""))
        self.info["カメラ"].setText(uniq("Model")); self.info["レンズ"].setText(uniq("LensModel")); self.info["焦点距離"].setText(uniq("FocalLength") + " mm")
        self.info["露出"].setText(f"{uniq('ExposureTime')}秒  {uniq('FNumber', fnum)}  ISO {uniq('ISOSpeedRatings')}")
        t = sorted(e["DateTimeOriginal"] for e in ex if e.get("DateTimeOriginal")); self.info["撮影時刻"].setText(f"{t[0]} 〜 {t[-1][11:] if t[-1][:10] == t[0][:10] else t[-1]}" if t else "不明")
        self.stage.setText(f"評価が終わりました。{len(rows)}枚中 {sum(bool(r['reject']) for r in rows)}枚を自動で除外")

    # ---- 2 品質評価
    def _quality_tab(self):
        w = QWidget(); v = QVBoxLayout(w); v.setContentsMargins(0, 12, 0, 6)
        self.by_pct, self.by_cnt = QRadioButton("採用率"), QRadioButton("枚数"); self.by_pct.setChecked(True)
        self.slider = QSlider(Qt.Horizontal); self.slider.setRange(1, 100); self.slider.setValue(100); self.slider.setMinimumWidth(320)
        self.pct = QSpinBox(); self.pct.setRange(1, 100); self.pct.setValue(100); self.pct.setSuffix(" %")
        self.cnt = QSpinBox(); self.cnt.setRange(1, 9999); self.cnt.setValue(50); self.cnt.setSuffix(" 枚"); self.cnt.setEnabled(False)
        self.slider.valueChanged.connect(self.pct.setValue); self.pct.valueChanged.connect(self.slider.setValue)
        self.pct.valueChanged.connect(self.rerank); self.cnt.valueChanged.connect(self.rerank); self.by_pct.toggled.connect(self._mode)
        self.b_auto = button("手動の変更を戻す", self.reset_manual)
        v.addLayout(row(self.by_pct, self.slider, self.pct, self.by_cnt, self.cnt, self.b_auto))
        self.summary = QLabel(); v.addWidget(self.summary)
        self.chart = ScoreChart(); self.chart.picked.connect(self.select)
        self.model = RankModel(self); self.model.toggled.connect(self.toggle)
        self.proxy = QSortFilterProxyModel(self); self.proxy.setSourceModel(self.model); self.proxy.setSortRole(Qt.UserRole)
        self.table = QTableView(); self.table.setModel(self.proxy); self.table.setSortingEnabled(True); self.table.sortByColumn(1, Qt.AscendingOrder)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows); self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().hide(); self.table.verticalHeader().setDefaultSectionSize(26); self.table.setShowGrid(False)
        self.table.selectionModel().currentRowChanged.connect(lambda i, _: i.isValid() and self.select(self.model.rows[self.proxy.mapToSource(i).row()]["name"]))
        for c, s in enumerate([52, 52, 150, 92, 72, 110] + [120] * 9): self.table.setColumnWidth(c, s)
        lw = QWidget(); lv = QVBoxLayout(lw); lv.setContentsMargins(0, 0, 0, 0); lv.addWidget(self.chart, 2); lv.addWidget(self.table, 3)
        rw = QWidget(); rv = QVBoxLayout(rw); rv.setContentsMargins(8, 0, 0, 0); self.q_name, self.q_view = QLabel("フレームを選ぶと拡大表示します"), ImageView()
        rv.addWidget(self.q_name); rv.addWidget(self.q_view, 1); rv.addLayout(row(button("全体", self.q_view.fit), button("等倍", lambda: self.q_view.zoom_to(1)), button("3倍", lambda: self.q_view.zoom_to(3)), QLabel("ホイールで拡大、ドラッグで移動")))
        sp = QSplitter(); sp.addWidget(lw); sp.addWidget(rw); sp.setStretchFactor(0, 3); sp.setStretchFactor(1, 2); sp.setSizes([780, 540]); v.addWidget(sp, 1)
        return w

    def _mode(self):
        p = self.by_pct.isChecked(); self.slider.setEnabled(p); self.pct.setEnabled(p); self.cnt.setEnabled(not p); self.rerank()

    def selection(self, cfg):
        cfg.top_percent = float(self.pct.value()); cfg.top_count = 0 if self.by_pct.isChecked() else self.cnt.value()
        cfg.include, cfg.exclude = sorted(self.include), sorted(self.exclude); return cfg

    def rerank(self):
        if self.rows: self._set_rows(rank(self.rows, self.selection(copy.deepcopy(self.cfg))), False)

    def toggle(self, name, on):
        """手動の選択は、採用率を動かしても維持する。"""
        self.include.discard(name); self.exclude.discard(name)
        auto = next(r["used"] for r in rank(copy.deepcopy(self.rows), self.selection(copy.deepcopy(self.cfg))) if r["name"] == name)
        if on != auto: (self.include if on else self.exclude).add(name)
        self.rerank()

    def reset_manual(self):
        self.include.clear(); self.exclude.clear(); self.rerank()

    def _set_rows(self, rows, fresh=True):
        self.rows = rows
        if fresh and rows: self.rows = rows = rank(rows, self.selection(copy.deepcopy(self.cfg)))
        self.model.set_rows(rows); self.chart.set_rows(rows); used = [r for r in rows if r["used"]]
        if rows:
            fr = float(np.nanmedian([r["focus_ratio"] for r in used])) if used else float("nan"); man = len(self.include) + len(self.exclude)
            self.summary.setText(f"採用 {len(used)}枚 / {len(rows)}枚　　除外 {sum(bool(r['reject']) for r in rows)}枚　　手動変更 {man}枚　　採用分のピント: 理想の {fr:.2f}倍（{verdict(fr)}）")
            self.info["ピント"].setText(f"ぼけ幅は理想の {fr:.2f}倍 — {verdict(fr)}")
            g = focus_grade(fr); self.info["ピント"].setStyleSheet(f"color:{tint(g).name()}" if g else "")
        else:
            self.summary.setText("先に「1 読み込み」で評価してください")
            for l in self.info.values(): l.setText("-"); l.setStyleSheet("")
        self._forget_verify([r["name"] for r in used])
        if getattr(self, "adv_for", None) not in (None, self._pool()): self.adv_for = None; self.adv.setText("写真の選び方が変わりました。もう一度調べてください"); self.adv.setToolTip(""); self.adv.setMinimumHeight(0); self.adv.setStyleSheet(f"color:{MUTED}")
        if fresh: self._fill_grid()
        else: self._mark_grid()
        self._sync_enabled()

    def _fill_grid(self):
        if self.thumbs: self.thumbs.stop.set(); self.thumbs.wait(); self.thumbs = None
        self.grid.clear(); self.thumb_items = {}; blank = QPixmap(132, 132); blank.fill(QColor("#0c0c0c"))
        for r in self.rows:
            it = QListWidgetItem(QIcon(blank), ""); it.setData(Qt.UserRole, r["name"]); it.setTextAlignment(Qt.AlignCenter); self.grid.addItem(it); self.thumb_items[r["name"]] = it
        self._mark_grid()
        if self.rows:
            self.thumbs = Thumbs([(r["name"], r["crop"]) for r in self.rows], parent=self); self.thumbs.ready.connect(self._thumb); self.thumbs.start()

    def _thumb(self, name, img):
        if name in self.thumb_items: self.thumb_items[name].setIcon(QIcon(QPixmap.fromImage(img)))

    def _mark_grid(self):
        for r in self.rows:
            it = self.thumb_items.get(r["name"])
            if it:
                st = f"{r['rank']}位" if r["used"] else "除外" if r["reject"] else "不採用"
                it.setText(f"{r['name']}\n{st}"); it.setForeground(QColor("#efefef" if r["used"] else "#7a7a7a"))

    def select(self, name):
        if name == self.current: return
        r = next((r for r in self.rows if r["name"] == name), None)
        if not r: return
        self.current = name; self.chart.select(name)
        i = next(k for k, q in enumerate(self.model.rows) if q["name"] == name); j = self.proxy.mapFromSource(self.model.index(i, 0))
        if self.table.currentIndex().row() != j.row(): self.table.selectRow(j.row())
        self.table.scrollTo(j); self.grid.setCurrentItem(self.thumb_items[name])
        try: c = read_crop(r["crop"])
        except OSError as e: return self.error(f"作業データを読めません。もう一度評価してください（{e}）")
        self.q_view.set_image(to_qimage(view8(green_linear(c.cfa, c.black)[::-1, ::-1])))
        self.q_name.setText(f"{name}　{r['rank']}位　スコア {r['score']:.2f}　ぼけ比 {r['focus_ratio']:.2f}　{'・'.join(r['reject'])}")

    # ---- 3 スタック
    def _stack_tab(self):
        w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 12, 0, 6); left = QWidget(); left.setFixedWidth(370); v = QVBoxLayout(left); v.setContentsMargins(0, 0, 10, 0)
        self.s_used = QLabel(); self.s_used.setWordWrap(True); v.addWidget(self.s_used)
        g = QGroupBox("自動判断"); gv = QVBoxLayout(g)
        self.b_easy = button("おまかせで合成", lambda: self.start_advise(True), True, "この写真に合う重ね方を実測で選び、そのまま合成します")
        self.b_advise = button("調べるだけ", lambda: self.start_advise(False), tip="おすすめの設定を下の欄に反映します。合成はしません")
        self.adv = note(ADVICE); gv.addLayout(row(self.b_easy, self.b_advise)); gv.addWidget(self.adv); v.addWidget(g)
        self.opts = g = QGroupBox("合成"); f = QFormLayout(g)
        def combo(items):
            c = QComboBox()
            for t, d in items: c.addItem(t, d)
            return c
        self.o_combine = combo([("平均（推奨）", "mean"), ("品質で重み付け", "weighted"), ("外れ値を除いた平均", "sigma"), ("中央値", "median")])
        self.o_method = combo([("自動（推奨）", "auto"), ("生画素を直接積む", "cfa"), ("線形デモザイク", "linear")])
        self.o_method.setToolTip("自動: 40枚以上は生画素を直接積み、それ未満は線形デモザイク")
        self.o_local = QCheckBox("大気のゆがみを局所的に補正"); self.o_local.setChecked(True)
        self.o_scale = QDoubleSpinBox(); self.o_scale.setRange(1, 3); self.o_scale.setSingleStep(.5); self.o_scale.setSuffix(" 倍")
        f.addRow("合成方法", self.o_combine); f.addRow("方式", self.o_method); f.addRow("", self.o_local); f.addRow("出力の大きさ", self.o_scale); v.addWidget(g)
        self.opts2 = g = QGroupBox("仕上げ（レタッチ用の出力には影響しません）"); f = QFormLayout(g)
        self.o_sharp = QCheckBox("シャープ化する"); self.o_sharp.setChecked(True)
        self.o_wb = combo([("月面を無彩色に", "moon"), ("カメラの昼光", "daylight")])
        self.o_tone = QDoubleSpinBox(); self.o_tone.setRange(.5, 3); self.o_tone.setSingleStep(.1); self.o_tone.setValue(self.cfg.tone_gamma); self.o_tone.setToolTip("1 で無調整")
        f.addRow("", self.o_sharp); f.addRow("色", self.o_wb); f.addRow("コントラスト", self.o_tone); v.addWidget(g)
        self.b_run = button("この設定で合成", self.start_run); self.b_cfg = button("設定を読み込む", self.load_settings, tip="以前の settings.json を開き、選別と合成の設定を復元します"); v.addSpacing(6); v.addLayout(row(self.b_run, self.b_cfg))
        self.batch_box = g = QGroupBox("採用率を変えてまとめて合成"); gl = QGridLayout(g); self.batch = {}
        for i, p in enumerate(BATCH): c = QCheckBox("全て" if p == 100 else f"上位 {p}%"); c.setChecked(p in (10, 30, 100)); self.batch[p] = c; gl.addWidget(c, i // 3, i % 3)
        self.b_batch = button("まとめて合成", self.start_batch); gl.addWidget(self.b_batch, 2, 0, 1, 2); v.addWidget(g)
        self.logbox = QPlainTextEdit(); self.logbox.setReadOnly(True); self.logbox.setMaximumBlockCount(2000); self.logbox.setMinimumHeight(40); self.logbox.setPlaceholderText("処理の記録"); v.addWidget(self.logbox, 1)
        rw = QWidget(); rv = QVBoxLayout(rw); rv.setContentsMargins(0, 0, 0, 0)
        self.a_frame = QComboBox(); self.a_frame.setMinimumWidth(170); self.a_frame.currentIndexChanged.connect(self.show_align)
        self.a_mode = combo([("基準と交互に表示", "blink"), ("差分", "diff"), ("このフレーム", "frame"), ("基準", "ref")]); self.a_mode.currentIndexChanged.connect(self.show_align)
        self.a_info = note("合成すると、フレームごとの位置合わせ結果をここで確認できます"); self.a_view = ImageView()
        rv.addLayout(row(QLabel("位置合わせの確認"), self.a_frame, self.a_mode, button("全体", self.a_view.fit), button("等倍", lambda: self.a_view.zoom_to(1)), button("3倍", lambda: self.a_view.zoom_to(3))))
        rv.addWidget(self.a_info); rv.addWidget(self.a_view, 1); h.addWidget(left); h.addWidget(rw, 1)
        return w

    def config(self):
        c = self.selection(copy.deepcopy(self.cfg))
        c.combine, c.method, c.local_align, c.scale = self.o_combine.currentData(), self.o_method.currentData(), self.o_local.isChecked(), self.o_scale.value()
        c.sharpen, c.white_balance, c.tone_gamma = self.o_sharp.isChecked(), self.o_wb.currentData(), round(self.o_tone.value(), 3); c.validate(); return c

    def load_settings(self):
        p = QFileDialog.getOpenFileName(self, "settings.json", self.out.text(), "設定 (*.json)")[0]
        if p: self.apply_settings(p)

    def apply_settings(self, path):
        try: c = Config.load(path); c.validate()
        except (ValueError, OSError, TypeError, AttributeError) as e: return self.error(f"設定を読めません: {e}")
        self._apply_config(c); self.stage.setText("設定を読み込みました" + ("（採用率は整数に丸めました）" if c.top_percent != round(c.top_percent) else ""))

    def _apply_config(self, c):
        names = {r["name"] for r in self.rows}; self.include, self.exclude = set(c.include) & names, set(c.exclude) & names; self.cfg = c
        ws = (self.pct, self.slider, self.cnt, self.by_pct, self.by_cnt)
        for x in ws: x.blockSignals(True)
        self.by_cnt.setChecked(bool(c.top_count)); self.by_pct.setChecked(not c.top_count); self.pct.setValue(round(c.top_percent)); self.slider.setValue(round(c.top_percent))
        if c.top_count: self.cnt.setValue(c.top_count)
        for x in ws: x.blockSignals(False)
        for w, v in ((self.o_combine, c.combine), (self.o_method, c.method), (self.o_wb, c.white_balance)): w.setCurrentIndex(w.findData(v))
        self.o_local.setChecked(c.local_align); self.o_scale.setValue(c.scale); self.o_sharp.setChecked(c.sharpen); self.o_tone.setValue(c.tone_gamma); self._mode()

    def _next_dir(self, base, cfg, n):
        k = max([int(m[1]) for p in base.glob("*") if p.is_dir() and (m := re.match(r"(\d+)_", p.name))], default=0) + 1
        return base / f"{k:02d}_{n}枚_{COMBINE[cfg.combine]}"

    def _launch(self, cfgs):
        try: base = self.base()
        except (ValueError, OSError) as e: return self.error(str(e))
        src = list(self.src); counts = [sum(r["used"] for r in rank(copy.deepcopy(self.rows), c)) for c in cfgs]
        if 0 in counts: return self.error("採用フレームがありません")
        def work(log, prog, stop):
            out = []
            for i, (c, n) in enumerate(zip(cfgs, counts)):
                d = self._next_dir(base, c, n); tag = f"[{i + 1}/{len(cfgs)}] " if len(cfgs) > 1 else ""
                log(f"{tag}{n}枚を合成 -> {d.name}")
                run(src, d, c, base / "cache", log, lambda s, a, b, t=tag: prog(t + s, a, b), stop); out.append(d)
                self.job.done_dirs.append(d)
            return out
        self._start(work, self._stacked)

    def start_run(self):
        try: self._launch([self.config()])
        except ValueError as e: self.error(self._why(e))

    @staticmethod
    def _why(e):
        return "「外れ値を除いた平均」と「中央値」は、方式を「自動」か「線形デモザイク」にしてください" if "sigma/median" in str(e) else str(e)

    def start_advise(self, then_run):
        """実測でおすすめを選ぶ。then_run なら続けて合成まで行う。"""
        try: base = self.base(); cfg = self.config()
        except (ValueError, OSError) as e: return self.error(self._why(e))
        rows, src = copy.deepcopy(self.rows), list(self.src)
        def work(log, prog, stop):
            log("自動判断"); best, res = advise(rows, cfg, base / "cache", log, prog, stop); d = None
            if then_run:
                d = self._next_dir(base, best, res["frames"]); log(f"{res['frames']}枚を合成 -> {d.name}"); run(src, d, best, base / "cache", log, prog, stop)
            save_advice(res, d or base / f"自動判断_{len(rows)}枚"); return best, res, d
        self._start(work, self._advised)

    def _advised(self, r):
        best, res, d = r; self._apply_config(best); self._show_advice(res)
        if d: self._stacked([d]); self.stage.setText(f"おまかせの合成が終わりました: {advice_headline(res)}")
        else: self.stage.setText("おすすめを設定に反映しました。「この設定で合成」で合成できます")

    def _show_advice(self, res):
        c = res["config"]; pct = "全部" if c["top_percent"] == 100 else f"上位 {c['top_percent']:.0f}%"
        g = 1 if res["changed"] else 0; self.adv.setStyleSheet("color:#efefef"); self.adv.setToolTip("\n".join(advice_lines(res)))
        self.adv.setText((f"<b style='color:{tint(1).name()}'>標準の {res['vs_default'][0]:.2f}倍 ▲</b>" if g and res["vs_default"][0] > 1 else f"<b>{'異物を除く設定を選択' if g else '標準の設定が最適'}</b>") +
                         f"　細部のSNRは 1枚の {res['vs_single']:.1f}倍<br>{res['frames']}枚（{pct}）・{NAMES[c['method']]}・局所補正{'あり' if c['local_align'] else 'なし'}・{NAMES[c['combine']]}<br>" + "<br>".join("提案: " + t for t in res["tips"]))
        self.adv.setMinimumHeight(self.adv.heightForWidth(self.adv.width())); self.adv_for = self._pool()

    def _pool(self):
        """自動判断の前提になる写真。採用率を動かしただけでは変わらない。"""
        return [r["name"] for r in self.rows], sorted(self.include), sorted(self.exclude)

    def start_batch(self):
        ps = [p for p, c in self.batch.items() if c.isChecked()]
        if not ps: return self.error("採用率を1つ以上選んでください")
        try: c = self.config()
        except ValueError as e: return self.error(self._why(e))
        cfgs = []
        for p in ps: q = copy.deepcopy(c); q.top_percent, q.top_count = float(p), 0; cfgs.append(q)
        self._launch(cfgs)

    def _stacked(self, dirs):
        self._add_results(dirs); self._load_align(); self.tabs.setCurrentIndex(3); self.stage.setText(f"合成が終わりました: {dirs[-1]}")

    def _load_align(self):
        p = self.base() / "cache/last_align.npz"
        if not p.exists(): return
        with np.load(p) as z: self.align = {k: z[k] for k in z.files}
        if "shifts" not in self.align: self.align = None; return
        self.align["ref_img"] = np.load(str(self.align["ref"]))
        self.a_frame.blockSignals(True); self.a_frame.clear(); self.a_frame.addItems([str(n) for n in self.align["names"]]); self.a_frame.blockSignals(False); self.show_align()

    def show_align(self):
        self.blink.stop(); i = self.a_frame.currentIndex(); a = self.align
        if a is None or i < 0: return
        try: c = read_crop(str(a["crops"][i]))
        except OSError as e: return self.error(f"作業データを読めません（{e}）")
        g = green_linear(c.cfa, c.black); ref, M = a["ref_img"], a["M"][i]; F = shift_field(a["shifts"][i], g.shape, self.cfg.field_sigma)
        w = warp_local(g, M, F); m = ref > 100; w = w * (np.median(ref[m]) / np.median(w[m])); f = lambda z: to_qimage(view8(z[::-1, ::-1])); mode = self.a_mode.currentData()
        self.pair, self.phase = [("基準", f(ref)), ("このフレーム", f(w))], 0
        if mode == "diff":
            s = lambda z: cv2.GaussianBlur(z, (0, 0), 1.2)
            d = (s(w) - s(ref))[::-1, ::-1]; self.a_view.set_image(to_qimage(np.clip(128 + d * .8, 0, 255).astype(np.uint8)))
        elif mode == "blink": self.a_view.set_image(self.pair[0][1]); self.blink.start()
        else: self.a_view.set_image(self.pair[mode == "frame"][1])
        s = a["shifts"][i]; self.a_label = f"回転 {np.degrees(np.arctan2(M[1, 0], M[0, 0])):.2f}度　局所ゆがみ {np.sqrt((s[:, 2:4] ** 2).sum(1).mean()):.2f}px（補正前）　一致度 {float(a['cc'][i]):.3f}"
        self.a_info.setText(self.a_label + ("　差分は灰色に近いほど一致" if mode == "diff" else ""))

    def _blink(self):
        if self.tabs.currentIndex() != 2 or not self.isVisible(): return
        self.phase ^= 1; n, img = self.pair[self.phase]; self.a_view.set_image(img); self.a_info.setText(f"{self.a_label}　表示中: {n}")

    # ---- 4 比較
    def _compare_tab(self):
        w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 12, 0, 6); left = QWidget(); left.setFixedWidth(300); v = QVBoxLayout(left); v.setContentsMargins(0, 0, 10, 0)
        v.addWidget(QLabel("結果（4つまで並べて表示）")); self.r_list = QListWidget(); self.r_list.itemChanged.connect(self._compare_changed); v.addWidget(self.r_list, 1)
        self.b_open = button("以前の結果を追加", self.open_result); v.addLayout(row(self.b_open))
        self.r_linear = QCheckBox("シャープ化前を表示"); self.r_linear.toggled.connect(self._compare); v.addWidget(self.r_linear)
        v.addLayout(row(button("全体", lambda: self._zoom(0)), button("等倍", lambda: self._zoom(1)), button("3倍", lambda: self._zoom(3))))
        v.addWidget(note("ホイールとドラッグは全画面で連動します"))
        self.b_save = button("選択中の画像を保存", self.save_result, True); v.addSpacing(6); v.addWidget(self.b_save)
        self.r_list.currentItemChanged.connect(lambda *_: self._sync_enabled())
        right = QWidget(); self.r_grid = QGridLayout(right); self.r_grid.setContentsMargins(0, 0, 0, 0); self.r_grid.setSpacing(6); self.panes = []
        for i in range(4):
            box = QWidget(); bv = QVBoxLayout(box); bv.setContentsMargins(0, 0, 0, 0); lab, view = QLabel(), ImageView(); bv.addWidget(lab); bv.addWidget(view, 1)
            view.moved.connect(lambda st, k=i: self._synced(k, st)); box.hide(); self.panes.append((box, lab, view))
        self.r_empty = note("合成が終わると、結果がここに並びます"); self.r_empty.setAlignment(Qt.AlignCenter); self.r_grid.addWidget(self.r_empty, 0, 0); h.addWidget(left); h.addWidget(right, 1)
        return w

    def open_result(self):
        d = QFileDialog.getExistingDirectory(self, "final.tif のあるフォルダ", self.out.text())
        if d: self._add_results([Path(d)]) if (Path(d) / "final.tif").exists() else self.error("そのフォルダに final.tif がありません")

    def _add_results(self, dirs):
        self.r_list.blockSignals(True); shown = sum(self.r_list.item(i).checkState() == Qt.Checked for i in range(self.r_list.count())); it = None
        for d in map(Path, dirs):
            key = str(d.resolve())
            if key in self.results or not (d / "final.tif").exists(): continue
            try: r = json.loads((d / "result.json").read_text(encoding="utf8")); lab = f"{d.name}\n{len(r['frames'])}枚・{METHOD.get(r['method'], r['method'])}・ぼけ比 {r['focus_ratio']:.2f}"
            except (OSError, ValueError, KeyError): lab = d.name
            self.results[key] = d; it = QListWidgetItem(lab); it.setData(Qt.UserRole, key); it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            on = shown < 4; shown += on; it.setCheckState(Qt.Checked if on else Qt.Unchecked); self.r_list.addItem(it)
        self.r_list.blockSignals(False)
        if it: self.r_list.setCurrentItem(it)
        self._compare(); self._sync_enabled()

    def _checked(self):
        return [self.r_list.item(i) for i in range(self.r_list.count()) if self.r_list.item(i).checkState() == Qt.Checked]

    def _compare_changed(self, item):
        if len(self._checked()) > 4:
            self.r_list.blockSignals(True); item.setCheckState(Qt.Unchecked); self.r_list.blockSignals(False); self.stage.setText("並べられるのは4つまでです")
        else: self._compare()

    def _compare(self):
        its = self._checked(); lin = self.r_linear.isChecked(); st = next((v.state() for b, _, v in self.panes if not b.isHidden()), None); self.r_empty.setVisible(not its)
        for i, (box, lab, view) in enumerate(self.panes):
            self.r_grid.removeWidget(box)
            if i >= len(its): box.hide(); continue
            d = self.results[its[i].data(Qt.UserRole)]
            try: a = tifffile.imread(d / ("stack_linear.tif" if lin else "final.tif"))
            except (OSError, ValueError) as e: box.hide(); self.error(f"{d.name} を開けません（{e}）"); continue
            if lin: a = srgb_encode(a / 65535.0) * 65535
            view.set_image(to_qimage((a / 257).astype(np.uint8))); lab.setText(its[i].text().replace("\n", "　")); self.r_grid.addWidget(box, i // 2, i % 2); box.show()
        if st and not st[3]:
            for b, _, v in self.panes: v.apply(st)

    def _synced(self, k, st):
        for i, (b, _, v) in enumerate(self.panes):
            if i != k and not b.isHidden(): v.fit_quiet() if st[3] else v.apply(st)

    def _zoom(self, z):
        for b, _, v in self.panes:
            if not b.isHidden(): v.fit() if z == 0 else v.zoom_to(z); break

    def save_result(self):
        it = self.r_list.currentItem()
        if not it: return
        d = self.results[it.data(Qt.UserRole)]; base = "moon_" + d.name
        p, kind = QFileDialog.getSaveFileName(self, "画像を保存", str(Path.home() / "Pictures" / (base + ".tif")), ";;".join(EXPORT))
        if p: self.export(d, Path(p), EXPORT.get(kind))

    def export(self, d, dst, src=None):
        """拡張子が優先。.tif だけは中身が複数あるので、選んだ種類 src で決める。"""
        n = dst.name.lower(); ext = next((e for e in (".linear.tif", ".dng", ".png", ".tiff", ".tif") if n.endswith(e)), None)
        if ext is None: ext = Path(src or "final.tif").suffix; dst = dst.with_name(dst.name + ext)
        src = d / {".linear.tif": "stack_linear.tif", ".dng": "stack.dng", ".png": "final.png"}.get(ext, src if src and src.endswith(".tif") else "final.tif")
        if not src.exists(): return self.error(f"この結果には {src.name} がありません。以前の版で作った結果です。もう一度合成すると作られます")
        if dst.exists() and dst.resolve() == src.resolve(): return self.error("同じファイルです。別の名前を指定してください")
        try: shutil.copyfile(src, dst)
        except OSError as e: return self.error(f"保存できませんでした: {e}")
        self.stage.setText(f"保存しました: {dst}")

    # ---- 5 効果の検証
    def _verify_tab(self):
        w = QWidget(); v = QVBoxLayout(w); v.setContentsMargins(0, 12, 0, 6)
        self.b_verify = button("効果を検証", self.start_verify, True); self.v_head = QLabel("スタッキングが本当に効いたかを、条件を1つずつ変えて測ります"); self.v_head.setStyleSheet("font-size: 16px"); self.v_head.setWordWrap(True)
        h = QHBoxLayout(); h.addWidget(self.b_verify); h.addSpacing(10); h.addWidget(self.v_head, 1); v.addLayout(h)
        v.addWidget(note("採用フレームを2組に分け、位置合わせまで別々に行い、両方に共通して写ったものだけを本物の模様として数えます。初回は200枚で2〜3分かかります。"))
        self.v_table = QTableWidget(0, 4); self.v_table.setHorizontalHeaderLabels(["調べたこと", "判定", "細部のSNR", "内訳"]); self.v_table.verticalHeader().hide(); self.v_table.setShowGrid(False); self.v_table.setWordWrap(True)
        self.v_table.setEditTriggers(QAbstractItemView.NoEditTriggers); self.v_table.setSelectionMode(QAbstractItemView.NoSelection); self.v_table.setFocusPolicy(Qt.NoFocus); self.v_table.horizontalHeader().setStretchLastSection(True)
        for c, s in enumerate((170, 110, 90)): self.v_table.setColumnWidth(c, s)
        self.v_chart = SnrChart(); left = QWidget(); lv = QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0); lv.addWidget(self.v_table, 3); lv.addWidget(self.v_chart, 2)
        right = QWidget(); g = QGridLayout(right); g.setContentsMargins(8, 0, 0, 0); self.v_panes = []
        for i in range(4):
            box = QWidget(); bv = QVBoxLayout(box); bv.setContentsMargins(0, 0, 0, 0); lab, view = QLabel(), ImageView(); view.setMinimumSize(160, 160); bv.addWidget(lab); bv.addWidget(view, 1); g.addWidget(box, i // 2, i % 2); self.v_panes.append((lab, view))
            view.moved.connect(lambda st, k=i: [q.fit_quiet() if st[3] else q.apply(st) for j, (_, q) in enumerate(self.v_panes) if j != k])
        sp = QSplitter(); sp.addWidget(left); sp.addWidget(right); sp.setSizes([760, 560]); v.addWidget(sp, 1)
        return w

    def _forget_verify(self, used):
        """選別が変わったら、以前の選別に対する結論を今のものと誤読させない。"""
        if used == getattr(self, "v_used", None): return
        self.v_used = used
        if self.v_table.rowCount():
            self.v_table.setRowCount(0); self.v_chart.set_result(None); self.v_head.setText("採用フレームが変わりました。もう一度検証してください")
            for lab, view in self.v_panes: lab.clear(); view.clear()

    def start_verify(self):
        try: base = self.base(); cfg = self.config()
        except (ValueError, OSError) as e: return self.error(self._why(e))
        rows = copy.deepcopy(self.rows); out = base / f"検証_{sum(r['used'] for r in rows)}枚"
        def work(log, prog, stop):
            log("効果の検証"); res, pics = verify(rows, cfg, base / "cache", log, prog, stop); save_report(res, pics, out); return res, crop_views(pics), out
        self._start(work, self._verified)

    def _verified(self, r):
        res, views, out = r; self.v_head.setText(headline(res)); self.v_chart.set_result(res); fs = res["findings"]; self.v_table.setRowCount(len(fs))
        for i, f in enumerate(fs):
            g = verdict_grade(f["verdict"])
            for c, t in enumerate((f["title"], f["verdict"] + MARK[g], f"{f['ratio'][0]:.2f}倍" if f["ratio"] and f["key"] != "blur" else "-", f["text"])): self.v_table.setItem(i, c, QTableWidgetItem(t))
            if g: self.v_table.item(i, 1).setForeground(tint(g))
        self.v_table.resizeRowsToContents()
        for (lab, view), (t, z) in zip(self.v_panes, views): lab.setText(t); view.set_image(to_qimage(z))
        self.tabs.setCurrentIndex(4); self.stage.setText(f"検証が終わりました: {out / 'verify.png'}")

    # ---- 共通
    def _start(self, fn, done):
        if self.job: return
        j = self.job = Job(fn, self); j.done_dirs = []
        j.log.connect(lambda m: self.logbox.appendPlainText(m.strip("\n"))); j.progress.connect(self._progress)
        j.done.connect(lambda r: self._end(lambda: done(r))); j.failed.connect(lambda m: self._end(lambda: self._partial(j, m))); j.cancelled.connect(lambda: self._end(lambda: self._partial(j, None)))
        self.bar.setRange(0, 0); self.stage.setText("開始しています"); self._sync_enabled(); j.start()

    def _partial(self, j, msg):
        if j.done_dirs: self._add_results(j.done_dirs)
        if msg is None: self.stage.setText("中断しました。もう一度実行すると続きから始まります")
        else: self.stage.setText("処理に失敗しました"); self.error(msg)

    def _end(self, then):
        j, self.job = self.job, None; j.wait(); j.deleteLater(); self.bar.setRange(0, 1); self.bar.setValue(0); self.bar.setTextVisible(False); self._sync_enabled(); then()

    def _progress(self, stage, n, total):
        if self.job and self.job.cancel.is_set(): return
        self.bar.setRange(0, total); self.bar.setValue(n); self.bar.setTextVisible(total > 0); self.bar.setFormat("%v / %m"); self.stage.setText(stage)

    def cancel(self):
        if self.job: self.job.cancel.set(); self.stop.setEnabled(False); self.stage.setText("中断しています（実行中のフレームの完了を待っています）")

    def _sync_enabled(self):
        if not hasattr(self, "stop"): return
        busy, ok = self.job is not None, bool(self.rows); used = sum(r["used"] for r in self.rows)
        for b in (self.b_folder, self.b_files, self.b_remove, self.b_out, self.out): b.setEnabled(not busy)
        self.b_score.setEnabled(bool(self.src) and not busy); self.stop.setEnabled(busy)
        for b in (self.b_run, self.b_batch, self.b_verify, self.b_easy, self.b_advise): b.setEnabled(ok and used > 0 and not busy)
        self.b_cfg.setEnabled(ok and not busy); self.b_save.setEnabled(self.r_list.currentItem() is not None)
        self.s_used.setText(f"{used}枚を合成します（「2 品質評価」で変更できます）" if ok else "先に「1 読み込み」で評価してください")

    def error(self, msg):
        QMessageBox.warning(self, "Syzyply", msg)

    def closeEvent(self, e):
        if self.job:
            if QMessageBox.question(self, "Syzyply", "処理中です。中断して終了しますか？\n終わったフレームは残り、次回は続きから始まります。") != QMessageBox.Yes: return e.ignore()
            j = self.job; self.job = None
            for s in (j.done, j.failed, j.cancelled, j.progress, j.log): s.disconnect()
            j.cancel.set(); j.wait()
        if self.thumbs: self.thumbs.stop.set(); self.thumbs.wait()
        e.accept()


def make_app(argv=()):
    app = QApplication.instance() or QApplication(["Syzyply", *argv]); app.setStyle("Fusion"); app.setStyleSheet(STYLE)
    p = QPalette()
    for r, c in ((QPalette.Window, "#222222"), (QPalette.WindowText, "#efefef"), (QPalette.Base, "#191919"), (QPalette.Text, "#efefef"), (QPalette.Button, "#333333"), (QPalette.ButtonText, "#efefef"), (QPalette.Highlight, "#1f6fc9"), (QPalette.PlaceholderText, "#808080")): p.setColor(r, QColor(c))
    app.setPalette(p)
    if sys.platform != "darwin": app.setWindowIcon(QIcon(str(Path(__file__).with_name("syzyply.ico"))))  # Mac は .app のアイコンを使う
    if sys.platform == "win32":  # タスクバーで python.exe のアイコンにまとめられないようにする
        import ctypes; ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Shogunism.Syzyply")
    return app


def main(argv):
    app = make_app(); w = Main(); w.show()
    if argv: w.add_src(argv)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
