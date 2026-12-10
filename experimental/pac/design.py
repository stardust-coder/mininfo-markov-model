"""Experimental d=1 PAC with fixed PPC/AAC nuisance coefficients."""
from functools import partial
import numpy as np
import torch
from mimm.torch_backend import TorchDesign, RestrictedTorchDesign


def features(w, model):
    p = w.shape[1] // 2
    a, b = w[0, :p], w[1, :p]
    A, B = w[0, p:], w[1, p:]
    pac = (A[:, None, None] * np.stack((np.cos(b), np.sin(b)), -1)[None]).ravel()
    blocks = [pac]
    if model in (2, 3, 4):
        diff = a[:, None] - b[None, :] if model == 3 else a-b
        blocks.append(np.stack((np.cos(diff), np.sin(diff)), -1).ravel())
    if model in (2, 3, 5):
        aa = A[:, None] * B[None, :] if model == 3 else A*B
        blocks.append(aa.ravel())
    return np.concatenate(blocks)


class NonnegativeGroups:
    def _group_ops(self, groups, weights):
        labels = np.arange(self.k) if groups is None else np.asarray(groups)
        if labels.shape != (self.k,) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError('Invalid group labels')
        ids, inverse = np.unique(labels, return_inverse=True)
        w = np.sqrt(np.bincount(inverse)) if weights is None else np.asarray(weights, float)
        if w.shape != ids.shape or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError('Invalid nonnegative group weights')
        label = torch.as_tensor(inverse, device=self.device)
        w = self.tensor(w)
        def norms(v):
            return torch.sqrt(torch.zeros_like(w).scatter_add_(0, label, v.square()))
        return ids, label, w, norms


class PACDesign(NonnegativeGroups, TorchDesign):
    def __init__(self, x, model, **kwargs):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] < 2 or x.shape[1] % 2 or model not in (1, 2, 3, 4, 5):
            raise ValueError('Expected phase/amplitude blocks and model 1 through 5')
        self.model = model
        self.p = x.shape[1] // 2
        self.v = torch.as_tensor(x, dtype=torch.float64, device=kwargs.get('device', 'cpu'))
        super().__init__(x, partial(features, model=model), order=1, **kwargs)

    def _blocks(self, t, s):
        p = self.p
        a, b = self.v[t, :p], self.v[s, :p]
        A, B = self.v[t, p:], self.v[s, p:]
        pac = (A[:, :, None, None] * torch.stack((b.cos(), b.sin()), -1)[:, None]).flatten(1)
        blocks = [pac]
        if self.model in (2, 3, 4):
            diff = a[:, :, None]-b[:, None, :] if self.model == 3 else a-b
            blocks.append(torch.stack((diff.cos(), diff.sin()), -1).flatten(1))
        if self.model in (2, 3, 5):
            aa = A[:, :, None]*B[:, None, :] if self.model == 3 else A*B
            blocks.append(aa.flatten(1))
        return torch.cat(blocks, 1)

    def _features(self, i, j):
        a, b = i+1, j+1
        def swap(t):
            return torch.where(t == a, b, torch.where(t == b, a, t))
        times = (a, b, a+1, b+1)
        out = self.v.new_zeros((len(i), self.k))
        for q, t in enumerate(times):
            valid = torch.ones_like(t, dtype=torch.bool)
            for old in times[:q]:
                valid &= t != old
            out += (self._blocks(t, t-1)-self._blocks(swap(t), swap(t-1))) * valid[:, None]
        return out

    def restrict(self, columns):
        return PACRestricted(self, columns)


class PACRestricted(NonnegativeGroups, RestrictedTorchDesign):
    from .refit import fit_refit

    def restrict(self, columns):
        return PACRestricted(self.parent, self.columns[np.asarray(columns, dtype=int)])
