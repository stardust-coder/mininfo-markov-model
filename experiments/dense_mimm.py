"""Unselected MIMM pseudo-likelihood fit (no ridge)."""
import json
import numpy as np
from mimm import MIMM
from .reporting import sha256


def fit_dense(args, x, h, dim, components, device):
    if args.l2!=0: raise ValueError("MIMM ridge is disabled")
    threshold = args.threshold
    if threshold is not None and (not np.isfinite(threshold) or threshold < 0):
        raise ValueError('threshold must be finite and nonnegative')
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Dense fitting requires an empty output directory')
    from .multitrial_mimm import make_trial_design
    from .trial_data import metadata
    design = make_trial_design(x, h, args.order, device=device,
                         chunk_size=args.chunk_size, design_mode=args.design_mode)
    model = MIMM(h, args.order).fit_design(design, alpha=0., l2=args.l2,
                                         max_iter=args.max_iter, tol=args.tol)
    res = model.result_
    if not res.success:
        raise RuntimeError(f'Dense fit failed: {res.message}; KKT={res.kkt_residual}')
    theta = model.theta_.reshape(args.order, dim, dim, components)
    lag = np.linalg.norm(theta, axis=-1)
    weights = np.linalg.norm(lag, axis=0)
    extra = {} if threshold is None else {'adjacency': (weights > threshold).astype(np.uint8)}
    np.savez_compressed(out/'best_model.npz', theta=theta, weights=weights,
                        weights_lag=lag, estimator='dense', order=args.order, **extra)
    config = dict(estimator='dense', features=args.features, order=args.order,
                  data=str(args.data), data_sha256=sha256(args.data), device=device,
                  l2=args.l2, tol=args.tol, max_iter=args.max_iter,
                  design_mode=args.design_mode, chunk_size=args.chunk_size,
                  target_multiplier=args.target_multiplier, source_multiplier=args.source_multiplier,
                  pac_phase_difference=args.pac_phase_difference, custom_h=args.custom_h,
                  custom_components=args.custom_components, threshold=threshold)
    config.update(metadata(x))
    (out/'config.json').write_text(json.dumps(config, indent=2))
    summary = dict(estimator='dense', objective=float(res.fun),
                   kkt_residual=float(res.kkt_residual), n_iter=int(res.nit),
                   selection='none' if threshold is None else 'weight_threshold')
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
