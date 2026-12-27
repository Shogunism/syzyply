<img src="assets/logo.svg" width="112" alt="Syzyply のロゴ">

# Syzyply

**Align the Moon. Ply the frames.**

月を連写した RAW（ソニーの ARW、ニコンの NEF）を放り込むと、いい写真を選んで、ぴったり重ねて、くっきりした1枚に仕上げる Windows アプリです（Mac 版もお試し中）。自分の α7 IV で撮った満月をきれいに仕上げたくて作りました。

読みは「シジプライ」。*syzygy*（天体が一直線に並ぶこと）+ *ply*（重ねた層）です。母音字はありません。

*A Windows app (Apple Silicon Mac beta available) that picks, aligns and stacks Moon bursts (Sony ARW / Nikon NEF). The UI is in Japanese.*

### [ダウンロード（Windows 64bit）](https://github.com/Shogunism/syzyply/releases/latest)

zip を展開して `Syzyply.exe` を開くだけ。Python はいりません。
署名を付けていないので、初回は「Windows によって PC が保護されました」と出ることがあります。「詳細情報」→「実行」で開けます。

### [Mac 版（お試し）](https://github.com/Shogunism/syzyply/releases/tag/mac-v0.4.0-beta.1)

**Apple Silicon（M1 以降）・macOS 15 以降**で動きます。Intel の Mac では動きません。中身は Windows 版の 0.4.0 と同じです。
zip を展開して `Syzyply.app` を開きます。初回は警告が出るので、「システム設定」→「プライバシーとセキュリティ」→「このまま開く」で許可してください。

作者が Mac を持っていないので、確かめたのは GitHub 上の Mac と合成した月の写真だけです。本物の ARW や NEF で動いたかどうか、[Issue](https://github.com/Shogunism/syzyply/issues) で教えてもらえると助かります。

![Syzyply の画面](assets/screenshot.png)

## できること

- **おまかせで合成** — 何枚使うか、どう重ねるかを、写真ごとに試して選びます
- **ズレていても OK** — 月が画面のどこにあっても、傾いていても自動で合わせます
- **良し悪しがひと目で分かる** — 良い値は緑の ▲、悪い値は赤の ▼
- **本当に効いたか確かめられる** — 1枚だけの場合と比べて、重ねた効果を数字と画像で見せます
- **レタッチ用に書き出し** — シャープ化前の 16bit TIFF と DNG も出せます
- **元の写真はそのまま** — RAW は読むだけで、書き換えません

## 使い方

1. **読み込み** — RAW のフォルダを追加して、「読み込んで評価」
2. **品質評価** — 気になる写真があれば、チェックを付け外し
3. **スタック** — 「おまかせで合成」
4. **比較・保存** — 見比べて、気に入ったものを保存
5. **効果の検証** — 重ねた効果を見たいときに

途中で止めても、同じ出力先でやり直せば続きから始まります。出力先の `cache` は作業用なので、終わったら消して大丈夫です。

### レタッチするなら

「4 比較・保存」の「選択中の画像を保存」で、種類を選べます。

| ファイル | どんなもの？ |
|---|---|
| `final.tif` / `final.png` | 仕上げ済み。そのまま使えます |
| `retouch.tif` | シャープ化もコントラスト調整もしていない TIFF。自分で仕上げたい人向け |
| `stack.dng` | ホワイトバランスも触りたい人向け。Photoshop / Lightroom で開けるかはまだ確認できていません |
| `stack_linear.tif` | リニアのままの TIFF。普通に開くと暗く見えます |

### コマンドでも使えます

```powershell
.\syzyply-cli.exe run --auto <RAWフォルダ> -o <出力先>
```

Mac では `Syzyply.app/Contents/MacOS/Syzyply` が同じ役目をします。`--auto` を外すと標準の設定で合成します。おすすめを見るだけなら `advise`、効果の検証だけなら `verify`、写真の評価だけなら `rank`。細かいオプションは `--help` で見られます。

## 気をつけてほしいこと

- 実際の写真で動作を確認したのは、Windows 11 で、α7 IV（600mm 前後）とニコン D5300（500mm）で撮った満月だけです
- 縮小 RAW（RAW S / sNEF）は読めません。カメラの設定を通常の RAW（サイズ L）にしてください。ニコンの高効率 RAW（HE / HE★）も、試せていませんが、おそらく読めません
- 違う機種の写真は一緒に重ねられません
- 同じ夜に撮った写真どうしを重ねてください。別の日だと月の欠け方や向きが変わるので、うまく合わないと思います
- 月が画面の端で切れている写真は自動で外れます

## しくみが気になる人へ

写真を2組に分けて別々に重ね、**両方に写ったものは本物、食い違うものはノイズ**と見なして、どの重ね方が良いかを決めています。手元の 191枚では、いちばん良い1枚と比べて、ノイズに対する細部のはっきりさが約11倍になりました。

自動判断の決め方、測定結果、苦手なことは [しくみのページ](docs/how-it-works.md) にまとめています。

## ソースから動かす

Windows 11 と Python 3.12 で動かしています。

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

あとは `Syzyply.bat` をダブルクリック。テストは `.venv\Scripts\python -m pytest tests` です（写真を使うテストは、写真がなければ飛ばします）。手元に月の写真がなければ、`scripts/make_sample.py` で合成した月の RAW を作れます。

<details>
<summary>配布版の作り方</summary>

`syzyply/__init__.py` の版を上げ、`packaging/notes/v0.3.0.md` のようにリリース文を書いて、`v0.3.0` のようなタグを push すると、GitHub Actions がテストからリリースまで済ませます。手元で作るなら:

```powershell
.venv\Scripts\python -m pip install pyinstaller==6.22.3
```

```powershell
.venv\Scripts\python packaging\build.py
```

Mac 版は `mac-v0.4.0-beta.1` のようなタグで、お試し版として公開されます。`mac` ブランチに push すると、公開せずに試せます。

アイコンは `assets/logo.svg` から `scripts/make_icon.py` で作っています。

</details>

## 似たソフト

月や惑星のスタックなら、[AutoStakkert!](https://www.autostakkert.com/) や [PlanetarySystemStacker](https://github.com/Rolf-Hempel/PlanetarySystemStacker)、[Siril](https://siril.readthedocs.io/en/latest/preprocessing/multipoint.html) が定番で、機能も実績もあちらが上です。Syzyply は「カメラの RAW をそのまま入れて、おまかせで仕上げる」ことに絞っています。

2組に分けて測る方法は、[lucky-snr](https://github.com/ecaglioti/lucky-snr) が先に公開しています。

## ロゴ

皆既月食の連続写真がもとです。欠けていく月と満ちていく月で **S**、あいだに赤い皆既の月が一直線に並びます。

## フィードバック

「動いた」「開けなかった」「うちのカメラだとこうなった」など、何でも [Issue](https://github.com/Shogunism/syzyply/issues) にどうぞ。

ライセンスは [MIT](LICENSE) です。ダウンロード版に入っている Qt や LibRaw などのライセンスは [こちら](packaging/THIRD_PARTY.md)。
