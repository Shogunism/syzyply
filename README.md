# Syzyply

**Align the Moon. Ply the frames.** Stacks RAW bursts into one sharp image.

*syzygy*（天体が一直線に並ぶこと）+ *ply*（重ねた層）。母音字なし。読みは「シジプライ」。

月面を連写した ARW から、選別・位置合わせ・スタック・仕上げまでを自動で行う。

## 使い方（画面）

`Syzyply.bat` をダブルクリックする。

1. **読み込み**: ARW のフォルダを追加（ドロップも可）し、出力先を決めて「読み込んで評価」。
2. **品質評価**: 採用率か枚数を決める。表のチェックで 1 枚ずつ変更でき、その変更は採用率を動かしても残る。
3. **スタック**: 「この設定で合成」。「まとめて合成」で採用率違いを一度に作れる。右側で位置合わせを確認できる。
4. **比較・保存**: 最大 4 つを並べ、拡大と移動は連動する。「選択中の画像を保存」で TIFF / PNG に書き出す。

処理はいつでも中断でき、同じ出力先で実行し直すと続きから始まる。結果は出力先に `01_191枚_平均` のような名前で追加され、上書きされない。
出力先の `cache` は作業データで、合成が済めば消してもよい（次回は最初から計算し直す）。

## 使い方（コマンド）

画面と同じ処理で、同じ設定なら出力も完全に一致する。

```powershell
.venv\Scripts\python -m syzyply run <ARWフォルダ> [<別のフォルダ> ...] -o <出力先>
```

月が画面のどこにあっても、どの角度でも自動で重ねる。ARW は読み取りでしか開かない。

| 出力 | 内容 |
|---|---|
| `final.tif` / `final.png` | 仕上げ済み（16bit sRGB） |
| `stack_linear.tif` | 未シャープ・リニアの 16bit。自分で現像する場合の素材 |
| `ranking.csv` | 全フレームの順位、指標、ぼけ比、除外理由 |
| `settings.json` / `result.json` | 使った設定、採用フレーム、回転角など。`--config settings.json` で再現できる |

主なオプション: `--top 50`（採用率%）、`--count 30`（枚数）、`--include` / `--exclude DSC01234`（手動選別）、`--combine weighted|sigma|median`、`--tone 1`（コントラスト調整なし）、`--wb daylight`、`--no-sharpen`。`rank` コマンドは評価だけを行う。

## 制約

- α7 IV（RGGB、600mm 前後で月の直径 1,328px 以下）を前提とする。月が画面端で欠けたフレームは自動で除外する。
- 位置と角度は補正できるが、別の日の撮影では月の欠け方と見える向き（秤動）が変わる。これは平面の変形では合わないため、同じ夜の撮影同士で重ねる。
- 焦点距離の違う素材の混在は未検証。
- ノイズの初期値は ISO250 の実測で、他の ISO へは比例で換算している（未検証）。

## 環境を作る

Windows 11 と Python 3.12 で動作を確認している。

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

テスト: `.venv\Scripts\python -m pytest tests`
