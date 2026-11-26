"""独自の依存関数の例。必要に応じて編集する。"""
import numpy as np

def h(w):
    # w[0]: 現在, w[1]: 1時点前, ...
    # 形状 (lag, target, source, component) の順番で返す。
    product = w[0][None, :, None] * w[1:, None, :]
    return np.stack((product, np.tanh(product)), axis=-1).ravel()
