"""Fixed identity-reader coordinates and bias-preserving carrier risk."""
import numpy as np

def identity_coordinates(projection,alpha,beta):
    return (np.asarray(projection,dtype=np.float64)-np.asarray(beta))/np.asarray(alpha)

def deployment_error(source,observed,alpha,beta):
    return identity_coordinates(observed,alpha,beta)-np.asarray(source,dtype=np.float64)

def fixed_reader_risk(source, observations, alpha, beta, allowed):
    """Return per-condition MSE and bias in frozen Identity-reader coordinates.

    Both moments use denominator N. Do not re-fit the affine map per attack,
    re-center errors, or replace signed alpha by abs(alpha). Source standard
    deviation (used separately for QIM steps) keeps its existing convention.
    Only explicitly allowed conditions are accessed, including for diagnostics.
    """
    allowed = tuple(allowed)
    if not allowed:
        raise ValueError('at least one allowed calibration condition is required')
    source = np.asarray(source, dtype=np.float64)
    if source.ndim != 2 or len(source) < 2:
        raise ValueError('source must have shape [N, carriers] with N >= 2')
    mse, bias = [], []
    for name in allowed:
        observed = np.asarray(observations[name], dtype=np.float64)
        if observed.shape != source.shape:
            raise ValueError(f'condition {name!r} must match source shape')
        # Invalid gains produce non-finite risk and are excluded by the ranker.
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            error = deployment_error(source, observed, alpha, beta)
            mse.append(np.mean(error ** 2, axis=0))
            bias.append(np.mean(error, axis=0))
    mse = np.stack(mse)
    return dict(allowed_conditions=np.asarray(allowed, dtype=str),
                condition_mse=mse, condition_bias=np.stack(bias),
                worst_mse=np.max(mse, axis=0))


def rank_deployment(source, observations, alpha, beta, q, allowed, count=144,
                    *, return_diagnostics=False):
    """Select the lowest q_j * max_r MSE_rj costs; optionally return moments."""
    q = np.asarray(q, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    risk = fixed_reader_risk(source, observations, alpha, beta, allowed)
    if q.shape != risk['worst_mse'].shape or alpha.shape != q.shape:
        raise ValueError('q and alpha must have one entry per carrier')
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError('count must be a positive integer')
    with np.errstate(invalid='ignore', over='ignore'):
        costs = q * risk['worst_mse']
    valid = np.flatnonzero(
        np.isfinite(q) & (q > 0) & np.isfinite(alpha) & (np.abs(alpha) > 1e-8)
        & (np.std(source, axis=0, ddof=1) > 1e-8) & np.isfinite(costs))
    if len(valid) < count:
        raise ValueError('insufficient valid carriers')
    indices = valid[np.argsort(costs[valid], kind='stable')][:count]
    if return_diagnostics:
        return indices, costs, risk
    return indices, costs
