"""画面を表示せずに実物のウィンドウを操作し、各画面を画像に残す。"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
def go():
    import numpy as np, tifffile
    from PySide6.QtCore import Qt
    from syzyply.gui import app as A
    q = A.make_app(); w = A.Main(); w.setAttribute(Qt.WA_DontShowOnScreen); w.show(); errs = []; w.error = lambda m: (errs.append(m), print("ERR", m))
    S = ROOT / "cache/shots"; S.mkdir(exist_ok=True)
    def spin(s): t = time.time(); [(q.processEvents(), time.sleep(.01)) for _ in iter(lambda: time.time() - t < s, False)]
    def shot(n): spin(.3); w.grab().save(str(S / f"{n}.png"))
    def busy(lim=400):
        t = time.time(); gap = last = 0; last = time.time()
        while w.job and time.time() - t < lim: q.processEvents(); n = time.time(); gap = max(gap, n - last); last = n; time.sleep(.005)
        print(f"job {time.time()-t:.0f}s 最長の画面停止 {gap:.2f}s", flush=True)
    shot("0_start"); w.add_src([ROOT / "data/set2", ROOT / "data/set3", ROOT / "data/raw"]); w.out.setText(str(ROOT / "output/gui")); w.start_score(); busy(); w.thumbs.wait(); shot("1_load")
    w.tabs.setCurrentIndex(1); w.select(w.rows[4]["name"]); w.pct.setValue(50); n = w.rows[2]["name"]; w.toggle(n, False); w.toggle("DSC03980", True); print(sorted(w.include), sorted(w.exclude), w.summary.text()); shot("2_quality")
    w.toggle(n, True); assert not w.exclude; w.reset_manual(); t = time.time(); w.pct.setValue(100); print("スライダー応答", round(time.time() - t, 3))
    w.tabs.setCurrentIndex(2); w.start_run(); busy(); d = list(w.results.values())[0]
    print("CLIと一致:", [np.array_equal(tifffile.imread(d / f), tifffile.imread(ROOT / "output/final191" / f)) for f in ("final.tif", "stack_linear.tif")])
    w.tabs.setCurrentIndex(2); i = w.a_frame.findText("DSC04040"); w.a_frame.setCurrentIndex(i); w.a_mode.setCurrentIndex(1); shot("3_stack")
    for p, c in w.batch.items(): c.setChecked(p in (5, 10))
    w.start_batch(); spin(1.5); shot("3b_running"); busy(); w._add_results([ROOT / "output/final28"]); w._zoom(3); shot("4_compare")
    a = w.panes[0][2].state(); b = w.panes[3][2].state(); print("同期", np.allclose(a[:3], b[:3], atol=.01), a, b)
    w.export(d, ROOT / "cache/shots/save_test.tif"); print((ROOT / "cache/shots/save_test.tif").stat().st_size, w.stage.text()); print("errors", errs, "results", [x.name for x in w.results.values()]); w.close()
if __name__ == "__main__": go()
