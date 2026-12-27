"""画面を一通り操作して画像に残す（Mac など、手元にない環境の見た目を確かめる用）。

python scripts/gui_tour.py <RAWフォルダ> <画像の出力先>
"""
import sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    from syzyply.gui import app as A
    src, shots = sorted(p for p in Path(sys.argv[1]).iterdir() if p.suffix.lower() in (".arw", ".nef")), Path(sys.argv[2]); shots.mkdir(parents=True, exist_ok=True); errs = []
    q = A.make_app(); w = A.Main(); w.error = errs.append; w.show(); print("画面の土台:", q.platformName(), " 文字:", w.fontInfo().family())

    def wait(limit=400):
        t = time.time()
        while w.job:
            assert time.time() - t < limit, w.stage.text(); q.processEvents(); time.sleep(.01)
        t = time.time()
        while time.time() - t < 1: q.processEvents(); time.sleep(.01)
    with tempfile.TemporaryDirectory() as t:
        w.add_src(src); w.out.setText(str(Path(t) / "出力")); w.start_score(); wait(); w.grab().save(str(shots / "1.png"))
        w.tabs.setCurrentIndex(1); w.select(w.rows[0]["name"]); wait(); w.grab().save(str(shots / "2.png"))
        w.b_easy.click(); wait(); w.grab().save(str(shots / "4.png")); w.tabs.setCurrentIndex(2); wait(); w.grab().save(str(shots / "3.png"))
        w.start_verify(); wait(); w.grab().save(str(shots / "5.png")); n = len(w.results); w.close()
    print("合成した数:", n, " エラー:", errs); sys.exit(bool(errs) or n != 1)
