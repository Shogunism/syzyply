"""画面。画像処理は一切持たず、pipeline をそのまま呼ぶ。"""


def launch(argv=()):
    from .app import main
    return main(list(argv))
