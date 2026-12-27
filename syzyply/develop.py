"""固定条件の現像。画像ごとに変わる補正は一切使わない。"""
import cv2
import numpy as np
import rawpy

# 緑の市松配列を線形補間するカーネル。線形なのでノイズの伝播を正確に扱える
_G = np.array([[0, .25, 0], [.25, 1, .25], [0, .25, 0]], np.float32)


def green_linear(cfa, black=0.0):
    """CFA -> 全解像度の緑 (float32, 黒レベル減算済み, リニア)。"""
    g = np.zeros(cfa.shape, np.float32)
    g[0::2, 1::2] = cfa[0::2, 1::2] - black
    g[1::2, 0::2] = cfa[1::2, 0::2] - black
    return cv2.filter2D(g, -1, _G, borderType=cv2.BORDER_REFLECT_101)


def rawpy_params(wb, demosaic=rawpy.DemosaicAlgorithm.AHD):
    return dict(demosaic_algorithm=demosaic, output_bps=16, gamma=(1, 1), no_auto_bright=True,
                user_wb=list(wb), user_black=512, user_sat=16383, adjust_maximum_thr=0.0, user_flip=0,
                output_color=rawpy.ColorSpace.raw, median_filter_passes=0,
                fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Off,
                highlight_mode=rawpy.HighlightMode.Clip, half_size=False)
