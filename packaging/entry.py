import multiprocessing, sys

if __name__ == "__main__":
    multiprocessing.freeze_support()  # 並列処理の子プロセスが画面を開かないよう、最初に呼ぶ
    from syzyply.__main__ import main
    sys.exit(main())
