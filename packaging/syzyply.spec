# python -m PyInstaller packaging/syzyply.spec --noconfirm
# Windows では exe、Mac では .app ができる。onedir にするのは、同梱した LGPL のライブラリ (Qt, LibRaw) を利用者が差し替えられるようにするため。
import sys
from pathlib import Path
ROOT = Path(SPECPATH).parent; sys.path.insert(0, str(ROOT))
from syzyply import __version__ as V
MAC = sys.platform == "darwin"
if not MAC:
    from PyInstaller.utils.win32.versioninfo import FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo
v4 = tuple(map(int, V.split("."))) + (0,)
info = None if MAC else VSVersionInfo(ffi=FixedFileInfo(filevers=v4, prodvers=v4), kids=[
    StringFileInfo([StringTable("041104B0", [StringStruct(k, v) for k, v in dict(FileDescription="Syzyply", ProductName="Syzyply", CompanyName="Shogunism", FileVersion=V, ProductVersion=V, LegalCopyright="Copyright (c) 2026 Shogunism, MIT License").items()])]),
    VarFileInfo([VarStruct("Translation", [0x0411, 1200])])])
ICO = str(ROOT / "syzyply/gui/syzyply.ico")

a = Analysis([str(ROOT / "packaging/entry.py")], pathex=[str(ROOT)], datas=[(ICO, "syzyply/gui")],
             excludes=["tkinter", "pytest", "IPython", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtNetwork"])
# 動画の読み書きと、OpenGL のソフトウェア描画は使わない
DROP = ("opencv_videoio_ffmpeg", "opengl32sw")
a.binaries = [b for b in a.binaries if not Path(b[0]).name.lower().startswith(DROP)]
pyz = PYZ(a.pure)
exe = lambda name, console: EXE(pyz, a.scripts, exclude_binaries=True, name=name, console=console, icon=str(ROOT / "packaging/syzyply.icns") if MAC else ICO, version=info, upx=False)
coll = COLLECT(exe("Syzyply", False), *([] if MAC else [exe("syzyply-cli", True)]), a.binaries, a.datas, upx=False, name="Syzyply")
if MAC:  # コマンドは Syzyply.app/Contents/MacOS/Syzyply に引数を付けて使う
    app = BUNDLE(coll, name="Syzyply.app", icon=str(ROOT / "packaging/syzyply.icns"), bundle_identifier="io.github.shogunism.syzyply", version=V,
                 info_plist=dict(CFBundleShortVersionString=V, LSMinimumSystemVersion="15.0", NSHighResolutionCapable=True, LSApplicationCategoryType="public.app-category.photography", NSHumanReadableCopyright="Copyright (c) 2026 Shogunism, MIT License"))
