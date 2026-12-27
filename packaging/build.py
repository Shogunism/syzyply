"""配布用の zip を作る:  python packaging/build.py  ->  dist/Syzyply-<版>-windows-x64.zip（Mac では -macos-arm64.zip）"""
import hashlib, importlib.metadata as md, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from syzyply import __version__

SKIP = {"pytest", "iniconfig", "pluggy", "Pygments", "colorama"}  # テスト用で、同梱されない


def main():
    subprocess.run([sys.executable, "-m", "PyInstaller", str(ROOT / "packaging/syzyply.spec"), "--noconfirm", "--distpath", str(ROOT / "dist"), "--workpath", str(ROOT / "build")], check=True, cwd=ROOT)
    mac = sys.platform == "darwin"; app = ROOT / "dist/Syzyply"
    if mac:  # 署名が壊れるので .app の中には何も足さず、隣に置く
        shutil.rmtree(app); app.mkdir(); (ROOT / "dist/Syzyply.app").rename(app / "Syzyply.app")
    lic = app / "licenses"; lic.mkdir()
    for f in (ROOT / "packaging/licenses").glob("*.txt"): shutil.copy(f, lic)
    shutil.copy(next(p for p in (Path(sys.base_prefix) / "LICENSE.txt", *Path(sys.base_prefix).glob("lib/python3*/LICENSE.txt")) if p.exists()), lic / "Python.txt")
    names = [l.split("==")[0] for l in (ROOT / "requirements.txt").read_text().split() if "==" in l]
    for n in [x for x in names if x not in SKIP] + ["pyinstaller"]:
        got = [f for f in md.files(n) or [] if ".dist-info" in str(f) and any(k in f.name.upper() for k in ("LICEN", "COPYING", "NOTICE", "AUTHORS"))]
        got += [f for f in md.files(n) or [] if ".dist-info" not in str(f) and f.name.upper().startswith(("LICENSE", "COPYING")) and f.suffix.lower() not in (".py", ".pyc")]
        if not got and n.lower() not in ("pyside6_essentials", "shiboken6"): print("ライセンス文が見つからない:", n)
        for f in got:
            d = lic / n / "_".join(f.parts[1:]); d.parent.mkdir(exist_ok=True); shutil.copy(f.locate(), d)
    shutil.copy(ROOT / "LICENSE", app / "LICENSE.txt"); shutil.copy(ROOT / "packaging/THIRD_PARTY.md", app)
    if mac:  # .app の中のリンクと実行権限を保つため ditto を使う
        z = ROOT / f"dist/Syzyply-{__version__}-macos-arm64.zip"; subprocess.run(["ditto", "-c", "-k", "--keepParent", str(app), str(z)], check=True)
    else: z = Path(shutil.make_archive(str(ROOT / f"dist/Syzyply-{__version__}-windows-x64"), "zip", ROOT / "dist", "Syzyply"))
    h = hashlib.sha256(z.read_bytes()).hexdigest(); z.with_suffix(".zip.sha256").write_text(f"{h}  {z.name}\n", newline="\n")
    print(z, f"{z.stat().st_size / 1e6:.0f}MB", h)


if __name__ == "__main__": main()
