# python -m PyInstaller packaging/syzyply.spec --noconfirm
# onedir にするのは、同梱した LGPL のライブラリ (Qt, LibRaw) を利用者が差し替えられるようにするため。
import sys
from pathlib import Path
from PyInstaller.utils.win32.versioninfo import FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo
ROOT = Path(SPECPATH).parent; sys.path.insert(0, str(ROOT))
from syzyply import __version__ as V
v4 = tuple(map(int, V.split("."))) + (0,)
info = VSVersionInfo(ffi=FixedFileInfo(filevers=v4, prodvers=v4), kids=[
    StringFileInfo([StringTable("041104B0", [StringStruct(k, v) for k, v in dict(FileDescription="Syzyply", ProductName="Syzyply", CompanyName="Shogunism", FileVersion=V, ProductVersion=V, LegalCopyright="Copyright (c) 2026 Shogunism, MIT License").items()])]),
    VarFileInfo([VarStruct("Translation", [0x0411, 1200])])])
ICO = str(ROOT / "syzyply/gui/syzyply.ico")

a = Analysis([str(ROOT / "packaging/entry.py")], pathex=[str(ROOT)], datas=[(ICO, "syzyply/gui")],
             excludes=["tkinter", "pytest", "IPython", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtNetwork"])
# 動画の読み書きと、OpenGL のソフトウェア描画は使わない
DROP = ("opencv_videoio_ffmpeg", "opengl32sw")
a.binaries = [b for b in a.binaries if not Path(b[0]).name.lower().startswith(DROP)]
pyz = PYZ(a.pure)
exe = lambda name, console: EXE(pyz, a.scripts, exclude_binaries=True, name=name, console=console, icon=ICO, version=info, upx=False)
coll = COLLECT(exe("Syzyply", False), exe("syzyply-cli", True), a.binaries, a.datas, upx=False, name="Syzyply")
