import numpy as np

def ar_features(w):
    return w[0, 0] * w[1:, 0]


def var_features(w):
    return np.einsum('i,lj->lij', w[0], w[1:]).ravel()


def torus_features(w):
    """Layout: lag, target, source, cos/sin target, cos/sin source."""
    u = np.stack((np.cos(w), np.sin(w)), axis=-1)
    return np.einsum('ia,ljb->lijab', u[0], u[1:]).ravel()


def phase_difference_features(w):
    """Layout (lag, target, source, cos/sin); angle = current target - past source."""
    delta = w[0][None, :, None] - w[1:, None, :]
    return np.stack((np.cos(delta), np.sin(delta)), axis=-1).ravel()


def phase_amplitude_features(w):
    """Rows: [phase_1,...,phase_p, amplitude_1,...,amplitude_p].
    Layout (lag, amplitude target, phase source, cos/sin). Phase is past.
    """
    w = np.asarray(w)
    if w.ndim != 2 or w.shape[1] < 2 or w.shape[1] % 2:
        raise ValueError('Expected equal phase and amplitude blocks')
    p = w.shape[1] // 2
    phase = w[1:, :p]
    return (w[0, p:][None, :, None, None] * np.stack((np.cos(phase), np.sin(phase)), axis=-1)[:, None, :, :]).ravel()
