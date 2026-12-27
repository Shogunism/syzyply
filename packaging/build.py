"""配布用の zip を作る:  python packaging/build.py  ->  dist/Syzyply-<版>-windows-x64.zip"""
import hashlib, importlib.metadata as md, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from syzyply import __version__

SKIP = {"pytest", "iniconfig", "pluggy", "Pygments", "colorama"}  # テスト用で、同梱されない


def main():
    subprocess.run([sys.executable, "-m", "PyInstaller", str(ROOT / "packaging/syzyply.spec"), "--noconfirm", "--distpath", str(ROOT / "dist"), "--workpath", str(ROOT / "build")], check=True, cwd=ROOT)
    app = ROOT / "dist/Syzyply"; lic = app / "licenses"; lic.mkdir()
    for f in (ROOT / "packaging/licenses").glob("*.txt"): shutil.copy(f, lic)
    shutil.copy(Path(sys.base_prefix) / "LICENSE.txt", lic / "Python.txt")
    names = [l.split("==")[0] for l in (ROOT / "requirements.txt").read_text().split() if "==" in l]
    for n in [x for x in names if x not in SKIP] + ["pyinstaller"]:
        got = [f for f in md.files(n) or [] if ".dist-info" in str(f) and any(k in f.name.upper() for k in ("LICEN", "COPYING", "NOTICE", "AUTHORS"))]
        got += [f for f in md.files(n) or [] if ".dist-info" not in str(f) and f.name.upper().startswith(("LICENSE", "COPYING")) and f.suffix.lower() not in (".py", ".pyc")]
        if not got and n.lower() not in ("pyside6_essentials", "shiboken6"): print("ライセンス文が見つからない:", n)
        for f in got:
            d = lic / n / "_".join(f.parts[1:]); d.parent.mkdir(exist_ok=True); shutil.copy(f.locate(), d)
    shutil.copy(ROOT / "LICENSE", app / "LICENSE.txt"); shutil.copy(ROOT / "packaging/THIRD_PARTY.md", app)
    z = Path(shutil.make_archive(str(ROOT / f"dist/Syzyply-{__version__}-windows-x64"), "zip", ROOT / "dist", "Syzyply"))
    h = hashlib.sha256(z.read_bytes()).hexdigest(); z.with_suffix(".zip.sha256").write_text(f"{h}  {z.name}\n", newline="\n")
    print(z, f"{z.stat().st_size / 1e6:.0f}MB", h)


if __name__ == "__main__": main()
