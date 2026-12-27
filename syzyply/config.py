"""処理設定。出力と一緒に JSON で保存し、同じ設定から同じ結果を再現する。"""
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

VERSION = 6  # 計算内容を変えたら上げる。古いキャッシュは自動で使われなくなる


@dataclass
class Config:
    # 選別
    weights: dict = field(default_factory=lambda: {"tenengrad": 1.0, "bandpower": 1.0})
    blur_reject: float = 0.7      # bandpower が上位水準(90%点)のこの割合を下回れば除外
    top_percent: float = 100.0    # 除外後のフレームに対する採用率
    top_count: int = 0            # 0 以外なら枚数で指定
    include: list = field(default_factory=list)   # 除外判定より優先して採用
    exclude: list = field(default_factory=list)   # 必ず除外
    # 位置合わせ
    local_align: bool = True
    field_sigma: float = 30.0
    min_cc: float = 0.8
    # 合成
    method: str = "auto"          # cfa: 生画素を直接積む / linear: 1枚ごとに線形デモザイク / auto
    combine: str = "mean"         # mean / weighted / sigma / median（後ろ2つは linear のみ）
    scale: float = 1.0
    # ノイズモデル: 分散[DN^2] = noise_gain*信号 + noise_read（ISO に比例させる）。noise_gain が 0 なら機種と写真から自動
    noise_gain: float = 0.0
    noise_read: float = 6.0
    noise_iso: int = 250
    # 仕上げ
    sharpen: bool = True
    psf_sigma: float = 0.0        # 0 なら月の縁から推定 [px]
    max_gain: float = 6.0
    white_balance: str = "moon"   # moon: 月面全体の平均を無彩色にする / daylight: カメラの昼光
    tone_gamma: float = 1.5       # final のコントラスト。1 で無調整（stack_linear には影響しない）
    pixel_um: float = 0.0         # 画素の間隔 [um]。0 なら機種と撮影情報から自動
    workers: int = 6

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf8"))
        if d.get("pixel_um") == 5.12 and d.get("noise_gain") == .655: d.update(pixel_um=0.0, noise_gain=0.0)  # 0.3.0 までの標準値（α7 IV 専用）
        bad = set(d) - {f.name for f in fields(cls)}
        if bad:
            raise ValueError(f"不明な設定: {sorted(bad)}")
        return cls(**d)

    def validate(self):
        if self.method not in ("auto", "cfa", "linear"): raise ValueError(f"method: {self.method}")
        if self.combine not in ("mean", "weighted", "sigma", "median"): raise ValueError(f"combine: {self.combine}")
        if self.combine in ("sigma", "median") and self.method == "cfa": raise ValueError("sigma/median は method=linear で使います")
        if self.white_balance not in ("moon", "daylight"): raise ValueError(f"white_balance: {self.white_balance}")
        if not 0 < self.top_percent <= 100: raise ValueError("top_percent は 0 より大きく 100 以下")
        if not 1 <= self.scale <= 3: raise ValueError("scale は 1-3")
