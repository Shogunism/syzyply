<img src="assets/logo.svg" width="112" alt="Syzyply のロゴ">

# Syzyply

**Align the Moon. Ply the frames.** Stacks RAW bursts into one sharp image.

*syzygy*（天体が一直線に並ぶこと）+ *ply*（重ねた層）。母音字なし。読みは「シジプライ」。

A Windows desktop app (Python) for Sony α7 IV full-disc Moon bursts. It ranks and aligns raw frames, stacks them, and then **tests whether stacking actually helped** with built-in controlled experiments. UI and docs are in Japanese.

月面を連写した ARW から、選別・位置合わせ・スタック・仕上げまでを自動で行う。

**[ダウンロード（Windows 64bit）](https://github.com/Shogunism/syzyply/releases/latest)** — zip を展開して `Syzyply.exe` を開く。Python は不要。

コード署名がないため、初回は「Windows によって PC が保護されました」と出ることがある。「詳細情報」→「実行」で起動する。

![191枚での検証結果](reports/verify_191.png)

## 何が独自か

個々の技術は、どれも新しい発明ではない。独自なのは**組み合わせと、効果を自分で疑う仕組み**にある。

- **対照実験を内蔵している。** 「1枚 / 大まかに重ねる / 精密に合わせる / 局所補正もする」「上位を選ぶ / 無作為に選ぶ / 下位を選ぶ」を同じ条件で比べ、どの工程がどれだけ効いたかを、誤差の範囲と「効いていない」という結論も含めて示す。
- **静止画 RAW の月面全体に特化している。** 動画（SER / AVI）への変換を挟まず ARW を直接読み、月の位置も角度も違う撮影をそのまま重ねる。40枚以上なら、色の補間をせずに生画素を直接積む。
- **シャープ化の強さをデータが決める。** 細かさごとの SNR を測り、信号がノイズに埋もれた帯域は強調しない。
- **ピントを絶対値で判定する。** 月の縁のぼけ幅を、レンズの F 値から計算した理想値と比べる。「この中では一番良い」だけの写真を良いと呼ばない。

### 先行するソフト

| ソフト | 重なる点 | 違い |
|---|---|---|
| [lucky-snr](https://github.com/ecaglioti/lucky-snr) / [lucky-moon](https://github.com/ecaglioti/lucky-moon) | 半分ずつのスタックから細かさごとの SNR を測る。**測り方の原理は同じ**で、公開も先 | あちらは SER 動画と、スタック設定どうしの比較が中心。Syzyply は ARW 静止画を扱い、工程ごとの対照（無作為抽出・下位選択・陰性対照）を自動で回す |
| [PlanetarySystemStacker](https://github.com/Rolf-Hempel/PlanetarySystemStacker) / [AutoStakkert!](https://www.autostakkert.com/) / [Siril](https://siril.readthedocs.io/en/latest/preprocessing/multipoint.html) | 選別と局所位置合わせによる月・惑星のスタック | 対象が広く、実績も機能も上。場所ごとに良いフレームを選ぶ機能は Syzyply にはない |

SNR の測り方は、低温電子顕微鏡で使われるフーリエリング相関の考え方に基づく。上の表は 2026年12月に各ソフトの公開文書を読んだ範囲のもので、画質の直接比較はしていない。

## 使い方（画面）

`Syzyply.exe`（ソースから使う場合は `Syzyply.bat`）をダブルクリックする。

1. **読み込み**: ARW のフォルダを追加（ドロップも可）し、出力先を決めて「読み込んで評価」。
2. **品質評価**: 採用率か枚数を決める。表のチェックで 1 枚ずつ変更でき、その変更は採用率を動かしても残る。良い値は緑の ▲、悪い値は赤の ▼ で示す（ぼけ比は絶対的な基準、ほかの指標は読み込んだ中の上位・下位 25%。値の大小が鮮明さと対応しない MFGS には付けない）。
3. **スタック**: 「この設定で合成」。「まとめて合成」で採用率違いを一度に作れる。右側で位置合わせを確認できる。
4. **比較・保存**: 最大 4 つを並べ、拡大と移動は連動する。「選択中の画像を保存」で TIFF / DNG / PNG に書き出す。レタッチするなら「レタッチ用」を選ぶ。
5. **効果の検証**: 「効果を検証」を押すと、スタッキングが本当に効いたかを対照実験で測る。

処理はいつでも中断でき、同じ出力先で実行し直すと続きから始まる。結果は出力先に `01_191枚_平均` のような名前で追加され、上書きされない。
出力先の `cache` は作業データで、合成が済めば消してもよい（次回は最初から計算し直す）。

## 使い方（コマンド）

画面と同じ処理で、同じ設定なら出力の画素も完全に一致する。ダウンロード版では `.venv\Scripts\python -m syzyply` を `syzyply-cli.exe` に読み替える。

```powershell
.venv\Scripts\python -m syzyply run <ARWフォルダ> [<別のフォルダ> ...] -o <出力先>
```

効果の検証だけを行う場合（`verify.png` と `verify.json` を出力）:

```powershell
.venv\Scripts\python -m syzyply verify <ARWフォルダ> -o <出力先>
```

月が画面のどこにあっても、どの角度でも自動で重ねる。ARW は読み取りでしか開かない。

| 出力 | 内容 |
|---|---|
| `final.tif` / `final.png` | 仕上げ済み（16bit sRGB） |
| `retouch.tif` | **レタッチ用**。シャープ化もコントラスト調整もしていない 16bit sRGB。開いてすぐ正しい明るさで見える |
| `stack.dng` | **レタッチ用**。色変換前のリニア DNG（16bit）。Camera Raw などでホワイトバランスや露出を RAW に近い感覚で調整できる |
| `stack_linear.tif` | 未シャープ・リニアの 16bit。色プロファイルを持たないため、そのまま開くと暗く見える |
| `ranking.csv` | 全フレームの順位、指標、ぼけ比、除外理由 |
| `settings.json` / `result.json` | 使った設定、採用フレーム、回転角など。`--config settings.json` で再現できる |

主なオプション: `--top 50`（採用率%）、`--count 30`（枚数）、`--include` / `--exclude DSC01234`（手動選別）、`--combine weighted|sigma|median`、`--tone 1`（コントラスト調整なし）、`--wb daylight`、`--no-sharpen`。`rank` コマンドは評価だけを行う。

## 効果の検証のしくみ

1. フレームを 2 組に分け、基準画像も位置合わせも**組ごとに独立**に行う。基準を共有すると、ノイズまで一致して数値が水増しされるため。
2. 両方に共通して写るものを信号、食い違うものをノイズとして、細かさごとに SNR を求める。単純なシャープネスと違い、ノイズを細部と取り違えない。
3. 条件を 1 つだけ変えて比べる。補間の回数、枚数、測る場所は条件間でそろえ、シャープ化前の画像で比べる。
4. 信号がないはずの組み合わせ（片方を 180 度回す）も測り、測定そのものが壊れていないかを確かめる。

191枚での結果（周期 4〜8px の模様で比較）:

| 調べたこと | 細部の SNR | 判定 |
|---|---|---|
| ベスト 1枚 → 191枚のスタック | 11.63倍（理論上の上限は √191 = 13.8倍） | 有効 |
| 大まかに重ねる → 精密に合わせる | 1.67倍 | 有効 |
| ＋ 局所補正 | 1.07倍 | 有効 |
| 無作為の 94枚 → 上位の 94枚 | 1.04倍 | わずかに有効 |
| 上位 94枚 → 191枚すべて | 1.35倍 | 有効 |

重ねるだけでは鮮明にならず、細部の強さは 0.86倍に**下がる**。得をするのはノイズが大きく減るからで、その分だけシャープ化に耐えられる。

判定の誤りは、正解の分かっている合成データ 400回で確かめた。差がないのに「差あり」と言った割合は SNR で 6.0%、細部の強さで 3.0%（狙いは 5%）。再現は `scripts/verify_calibration.py`。

測れないもの: 2 組に共通する誤り（センサー固有の固定模様など）は信号に数えられる。検証は線形デモザイクの緑で行うため、生画素を直接積む本番の画像や、色、仕上げ後の見た目の良さは直接には測っていない。

## 制約

- α7 IV（RGGB、600mm 前後で月の直径 1,328px 以下）を前提とする。月が画面端で欠けたフレームは自動で除外する。
- 位置と角度は補正できるが、別の日の撮影では月の欠け方と見える向き（秤動）が変わる。これは平面の変形では合わないため、同じ夜の撮影同士で重ねる。
- 焦点距離の違う素材の混在は未検証。
- ノイズの初期値は ISO250 の実測で、他の ISO へは比例で換算している（未検証）。

## ソースから使う

Windows 11 と Python 3.12 で動作を確認している。

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

テスト: `.venv\Scripts\python -m pytest tests`

`data/` は公開していないので、実写を使うテストは自動で飛ばされる。

### 配布版を作る

`syzyply/__init__.py` の版と `packaging/RELEASE_NOTES.md` を更新し、`v0.1.0` のようなタグを push すると、GitHub Actions がテスト・exe 化・動作確認をして Releases に公開する。手元で作る場合:

```powershell
.venv\Scripts\python -m pip install pyinstaller==6.22.3
```

```powershell
.venv\Scripts\python packaging\build.py
```

アイコンは `assets/logo.svg` から `scripts/make_icon.py` で作る。

## ロゴ

皆既月食の連続写真をもとにした。欠けていく月と満ちていく月が **S** を描き、その間に皆既の赤い月が一直線に並ぶ（*syzygy*）。

## ライセンス

[MIT](LICENSE)。依存ライブラリはそれぞれのライセンスに従う。ダウンロード版には PySide6 / Qt（LGPL-3.0）や LibRaw（LGPL-2.1 / CDDL-1.0）などを同梱していて、一覧とソースの入手先は [THIRD_PARTY.md](packaging/THIRD_PARTY.md) にある。

不具合や提案は Issue へ。評価指標は `syzyply/metrics.py` に `@metric` を付けた関数を足すだけで追加できる。
