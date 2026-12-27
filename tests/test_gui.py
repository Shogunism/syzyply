import json, time
from pathlib import Path
import numpy as np, pytest
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox
from syzyply.config import Config
from syzyply.gui import app as A
from syzyply.gui.widgets import METRICS

RAW = Path(__file__).resolve().parents[1] / "data/set2"
real = pytest.mark.skipif(not RAW.exists(), reason="実写 ARW がない環境")


@pytest.fixture
def win(monkeypatch):
    q = A.make_app(); w = A.Main(); w.setAttribute(Qt.WA_DontShowOnScreen); w.show(); w.errs = []; w.error = w.errs.append
    def pump(until, limit=120):
        t = time.time()
        while not until():
            assert time.time() - t < limit, w.stage.text(); q.processEvents(); time.sleep(.005)
    w.pump = pump; yield w
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes); w.close()


def rows(n=20):
    m = [k for k, _ in METRICS]
    return [dict(name=f"F{i:02d}", ok=True, mean=700.0, clipped=0.0, focus_ratio=1.2, crop="none", metrics={k: (10.0 if i < 3 else 80.0 + i) for k in m}) for i in range(n)]


def test_buttons_follow_state_and_bad_input_is_reported(win, tmp_path):
    assert not win.b_score.isEnabled() and not win.b_run.isEnabled() and not win.stop.isEnabled()
    win.add_src([tmp_path]); assert win.errs and not win.src


def test_manual_choice_survives_slider_and_reset(win):
    win._set_rows(rows()); used = lambda: {r["name"] for r in win.rows if r["used"]}
    assert len(used()) == 17
    win.toggle("F00", True); win.toggle("F19", False); assert "F00" in used() and "F19" not in used()
    win.pct.setValue(20); assert "F00" in used() and "F19" not in used() and len(used()) == 4
    win.toggle("F19", True); assert "F19" in used() and not win.exclude
    win.reset_manual(); assert len(used()) == 3 and "F00" not in used()
    win.by_cnt.setChecked(True); win.cnt.setValue(5); assert len(used()) == 5


def test_good_and_bad_values_are_marked(win):
    from syzyply.gui.widgets import BAD, GOOD, verdict_grade
    r = rows(); r[5]["focus_ratio"] = 2.4; r[6]["focus_ratio"] = 1.6; r[7]["focus_ratio"] = float("nan"); win._set_rows(r); m = win.model
    def cell(name, c):
        i = m.index([q["name"] for q in m.rows].index(name), c); f = m.data(i, Qt.ForegroundRole); return m.data(i), f and f.name()
    assert cell("F19", 3)[0].endswith("▲") and cell("F19", 3)[1] == GOOD and cell("F03", 3)[1] == BAD and cell("F11", 3)[1] not in (GOOD, BAD)
    assert [cell(f, 4) [1] for f in ("F08", "F05")] == [GOOD, BAD] and all(cell(f, 4)[1] not in (GOOD, BAD) for f in ("F06", "F07"))
    assert cell("F00", 5)[1] == BAD and not any(cell("F19", 6 + [k for k, _ in METRICS].index(k))[0].endswith(("▲", "▼")) for k in ("mfgs", "mfgs_smooth"))
    assert [verdict_grade(v) for v in ("有効", "わずかに有効", "差なし", "わずかに逆効果", "ぼけた", "正常", "要注意")] == [1, 1, 0, -1, -1, 1, -1]
    win._set_rows([]); win._set_rows(rows(3))


def test_settings_roundtrip(win, tmp_path):
    win._set_rows(rows()); Config(top_count=7, combine="sigma", tone_gamma=1.2, local_align=False, exclude=["F19"]).save(tmp_path / "s.json"); win.apply_settings(tmp_path / "s.json")
    c = win.config(); assert (c.top_count, c.combine, c.tone_gamma, c.local_align, c.exclude) == (7, "sigma", 1.2, False, ["F19"])
    (tmp_path / "bad.json").write_text('{"x": 1}'); win.apply_settings(tmp_path / "bad.json"); assert len(win.errs) == 1
    win.o_method.setCurrentIndex(win.o_method.findData("cfa")); win.start_run(); assert "線形デモザイク" in win.errs[-1] and win.job is None


@real
def test_cancel_resume_stack_and_export(win, tmp_path):
    src = sorted(RAW.glob("*.ARW"))[:5]; win.add_src(src)
    win.out.setText(str(RAW)); win.start_score(); assert "別に" in win.errs.pop()
    win.out.setText(str(tmp_path / "出力 先")); win.start_score(); win.pump(lambda: win.job is None); assert len(win.rows) == 5 and not win.errs
    win.start_run(); win.pump(lambda: "位置合わせ" in win.stage.text()); win.cancel(); win.pump(lambda: win.job is None)
    assert "中断" in win.stage.text() and not win.results and win.b_run.isEnabled()
    win.start_run(); win.pump(lambda: win.job is None); assert len(win.results) == 1 and not win.errs, win.errs
    d = next(iter(win.results.values())); assert len(json.loads((d / "result.json").read_text(encoding="utf8"))["frames"]) == 5
    win.export(d, tmp_path / "a.linear.tif"); assert (tmp_path / "a.linear.tif").read_bytes() == (d / "stack_linear.tif").read_bytes()
    for name, kind, want in (("b.tif", "retouch.tif", "retouch.tif"), ("c.dng", "final.tif", "stack.dng"), ("d", "stack.dng", "stack.dng"), ("e.tif", None, "final.tif")):
        win.export(d, tmp_path / name, kind); assert (tmp_path / (name if "." in name else name + ".dng")).read_bytes() == (d / want).read_bytes()
    (d / "stack.dng").unlink(); win.export(d, tmp_path / "f.dng"); assert "もう一度合成" in win.errs.pop() and not (tmp_path / "f.dng").exists()
    before = (d / "final.tif").read_bytes(); win.export(d, d / "final.tif"); assert win.errs.pop() and (d / "final.tif").read_bytes() == before
    win.o_combine.setCurrentIndex(win.o_combine.findData("sigma")); win.start_run(); win.pump(lambda: "合成" in win.stage.text() and win.bar.maximum() > 0); win.cancel(); win.pump(lambda: win.job is None)
    assert not win.errs and not list((tmp_path / "出力 先/cache").glob("cube*"))


@real
def test_close_while_running_stops_cleanly(win, monkeypatch, tmp_path):
    win.add_src(sorted(RAW.glob("*.ARW"))[5:11]); win.out.setText(str(tmp_path / "o")); win.start_score(); win.pump(lambda: win.bar.value() >= 1)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.No); win.close(); assert win.isVisible() and win.job
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes); win.close(); assert not win.isVisible() and win.job is None


@real
def test_verify_tab_shows_result_and_forgets_it_when_selection_changes(win, tmp_path):
    win.add_src(sorted(RAW.glob("*.ARW"))[:8]); win.out.setText(str(tmp_path / "o")); assert not win.b_verify.isEnabled(); win.start_score(); win.pump(lambda: win.job is None)
    win.by_cnt.setChecked(True); win.cnt.setValue(3); win.start_verify(); win.pump(lambda: win.job is None); assert "4 枚以上" in win.errs.pop()
    win.cnt.setValue(8); win.start_verify(); win.pump(lambda: win.job is None); assert not win.errs, win.errs
    assert "有効" in win.v_head.text() and win.v_table.rowCount() >= 6 and win.tabs.currentIndex() == 4 and len(list((tmp_path / "o").glob("検証_*/verify.png"))) == 1
    win.cnt.setValue(6); assert win.v_table.rowCount() == 0 and "もう一度" in win.v_head.text()


def test_advice_is_applied_and_forgotten_when_frames_change(win):
    from dataclasses import replace
    win._set_rows(rows()); best = replace(win.config(), top_percent=50.0, method="linear", local_align=False, combine="sigma")
    res = dict(changed=True, vs_default=[1.2, 1.1, 1.3], vs_single=4.0, frames=8, config=dict(top_percent=50.0, method="linear", local_align=False, combine="sigma"), steps=[], tips=["t"], foreign_px=0)
    win._advised((best, res, None)); c = win.config(); assert (c.top_percent, c.method, c.local_align, c.combine) == (50.0, "linear", False, "sigma") and "1.20倍" in win.adv.text() and not win.errs
    win.pct.setValue(80); assert "1.20倍" in win.adv.text()
    win.toggle("F19", False); assert "もう一度" in win.adv.text()


@real
def test_easy_mode_runs_from_the_screen(win, tmp_path):
    win.add_src(sorted(RAW.glob("*.ARW"))[:8]); win.out.setText(str(tmp_path / "o")); win.start_score(); win.pump(lambda: win.job is None)
    win.b_easy.click(); win.pump(lambda: win.job is None, 240); assert not win.errs and len(win.results) == 1, win.errs
    d = next(iter(win.results.values())); assert (d / "advice.json").exists() and (d / "final.tif").exists() and "1枚の" in win.adv.text()
