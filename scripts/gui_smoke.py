"""コンソールなし (pythonw) での動作確認。結果はファイルに書く。"""
import sys, time, tempfile, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); S = ROOT / "cache/shots"
if __name__ == "__main__":
    out = open(S / "smoke.txt", "w", encoding="utf8")
    try:
        from PySide6.QtCore import Qt
        from syzyply.gui import app as A
        q = A.make_app(); w = A.Main(); w.setAttribute(Qt.WA_DontShowOnScreen); w.show(); w.error = lambda m: out.write("ERR " + m + "\n")
        def wait():
            while w.job: q.processEvents(); time.sleep(.01)
            t = time.time()
            while time.time() - t < .6: q.processEvents()
        with tempfile.TemporaryDirectory() as t:
            w.add_src(sorted((ROOT / "data/set2").glob("*.ARW"))[:8]); w.out.setText(t); w.start_score(); wait(); w.grab().save(str(S / "s1.png"))
            w.tabs.setCurrentIndex(1); w.pct.setValue(60); w.select(w.rows[1]["name"]); wait(); w.grab().save(str(S / "s2.png"))
            w.start_run(); wait(); w.grab().save(str(S / "s4.png")); out.write(f"stdout={sys.stdout} results={len(w.results)} {w.stage.text()}\n"); w.close()
    except Exception: out.write(traceback.format_exc())
    out.close()
