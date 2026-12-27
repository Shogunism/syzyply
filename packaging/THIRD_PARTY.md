# 同梱しているソフトウェア

Syzyply 本体は MIT ライセンスです（`LICENSE.txt`）。配布版には次のソフトウェアを変更せずに同梱しています。全文は `licenses` フォルダにあります。

## LGPL のライブラリ

| 名前 | ライセンス | ソースコード |
|---|---|---|
| Qt 6.12.1 | LGPL-3.0 | https://download.qt.io/official_releases/qt/6.12/6.12.1/single/ |
| PySide6 / Shiboken6 6.12.1 | LGPL-3.0 | https://download.qt.io/official_releases/QtForPython/pyside6/ （`PySide6-6.12.1-src`） |
| LibRaw 0.22.2（rawpy 0.28.0 に含まれる） | LGPL-2.1 / CDDL-1.0 | https://github.com/LibRaw/LibRaw/tree/0.22.2 ・ https://github.com/letmaik/rawpy/tree/v0.28.0 |

Windows 版では、これらは `_internal` フォルダの `PySide6`、`shiboken6`、`rawpy` に独立した DLL / PYD として置いてあり、互換性のある自分でビルドした版に差し替えられます。その目的で Syzyply を改変・解析することを制限しません。Syzyply 自体のソースとビルド手順は https://github.com/Shogunism/syzyply にあります。

Mac 版では `Syzyply.app/Contents/Frameworks` に入っています。差し替えたあとは `codesign --force --deep --sign - Syzyply.app` で署名し直してください。Mac 版の OpenCV には FFmpeg（LGPL-2.1）などの共有ライブラリも含まれます。ソースとビルド手順は https://github.com/opencv/opencv-python にあります。

## そのほか

Python（PSF）、NumPy・SciPy・tifffile・ExifRead・contourpy・kiwisolver・cycler・python-dateutil（BSD 系）、OpenCV（Apache-2.0）、Matplotlib（PSF 系）、Pillow（MIT-CMU）、fontTools・pyparsing（MIT）、packaging（Apache-2.0 / BSD）、PyInstaller の起動部分（GPL-2.0、生成物への適用を除く例外つき）。
