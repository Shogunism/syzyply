import argparse, sys
from pathlib import Path
from . import __version__
from .config import Config
from .pipeline import run, score_all, write_ranking


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for f in (sys.stdout, sys.stderr):  # 日本語を表せない環境 (英語版 Windows のパイプなど) でも止まらない
        if hasattr(f, "reconfigure"): f.reconfigure(errors="replace")
    if not argv or argv[0] == "gui":
        from .gui import launch
        return launch(argv[1:])
    if argv[0] == "selfcheck":
        from .selfcheck import selfcheck
        return selfcheck()
    if argv[0] == "--version":
        print(f"Syzyply {__version__}"); return 0
    p = argparse.ArgumentParser(prog="syzyply", epilog="引数なし、または gui で画面を開く", description="月面 RAW (ARW / NEF) の選別・位置合わせ・スタック")
    p.add_argument("command", choices=["rank", "run", "verify", "advise"], help="advise: 写真に合う重ね方を実測で提案 / rank: 評価のみ / run: 画像の生成まで / verify: スタッキングの効果を対照実験で検証")
    p.add_argument("input", nargs="+", help="RAW (ARW / NEF) の入ったフォルダ（複数可）"); p.add_argument("-o", "--output", required=True)
    p.add_argument("--config", help="以前の settings.json"); p.add_argument("--cache")
    p.add_argument("--top", type=float, help="採用率 %%"); p.add_argument("--count", type=int, help="採用枚数")
    p.add_argument("--include", nargs="*", metavar="DSCxxxxx"); p.add_argument("--exclude", nargs="*", metavar="DSCxxxxx")
    p.add_argument("--combine", choices=["mean", "weighted", "sigma", "median"]); p.add_argument("--method", choices=["auto", "cfa", "linear"])
    p.add_argument("--scale", type=float); p.add_argument("--psf-sigma", type=float); p.add_argument("--no-sharpen", action="store_true"); p.add_argument("--no-local", action="store_true")
    p.add_argument("--wb", choices=["moon", "daylight"]); p.add_argument("--tone", type=float, help="コントラスト (1=無調整)")
    p.add_argument("--workers", type=int); p.add_argument("--auto", action="store_true", help="run と一緒に使い、重ね方を実測で選んでから合成する")
    a = p.parse_args(argv)
    try:
        cfg = Config.load(a.config) if a.config else Config()
        for k, v in dict(top_percent=a.top, top_count=a.count, include=a.include, exclude=a.exclude, combine=a.combine, method=a.method, scale=a.scale, psf_sigma=a.psf_sigma, workers=a.workers, white_balance=a.wb, tone_gamma=a.tone).items():
            if v is not None: setattr(cfg, k, v)
        if a.top is not None and a.count is None: cfg.top_count = 0
        if a.no_sharpen: cfg.sharpen = False
        if a.no_local: cfg.local_align = False
        cfg.validate()
        if a.command == "advise" or a.command == "run" and a.auto:
            from .advise import run_auto
            run_auto(a.input, a.output, cfg, a.cache, only_advise=a.command == "advise")
        elif a.command == "run":
            run(a.input, a.output, cfg, a.cache)
        elif a.command == "verify":
            from .verify import headline, run_verify
            print(headline(run_verify(a.input, a.output, cfg, a.cache)[0]))
        else:
            out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
            rows = score_all(a.input, cfg, a.cache or out / "cache"); write_ranking(rows, out / "ranking.csv")
            print(f"{len(rows)}枚を評価 / 除外候補 {sum(bool(r['reject']) for r in rows)}枚 -> {out/'ranking.csv'}")
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"エラー: {e}", file=sys.stderr); return 2


if __name__ == "__main__":
    sys.exit(main())
