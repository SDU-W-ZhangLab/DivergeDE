"""Two-branch NB2 fit with a shared, gene-specific log-linear size curve."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln, logsumexp

from ._model import (AlternativeFit, BRANCH_TRANSITION_SLOPE, DELTA_MAX, DELTA_MIN,
                     EPS, MAX_ETA, MIN_MU, NullFit, R_MAX, R_MIN)

LOG_R_LIMITS = tuple(np.log([R_MIN, R_MAX]))
SLOPE_LIMIT = 5.0


def _nb_terms(y, eta, log_r):
    mu = np.maximum(np.exp(eta), MIN_MU)
    r = np.exp(np.clip(log_r, *LOG_R_LIMITS))
    total = mu + r
    log_ratio = np.log(r) - np.log(total)
    ll = (gammaln(y + r) - gammaln(r) - gammaln(y + 1)
          + y * (np.log(mu) - np.log(total)) + r * log_ratio)
    d_eta = r * (y - mu) / total * (eta > np.log(MIN_MU))
    d_log_r = r * (digamma(y + r) - digamma(r) + np.log(r) + 1 - np.log(total) - (y + r) / total)
    d_log_r *= (log_r >= LOG_R_LIMITS[0]) & (log_r <= LOG_R_LIMITS[1])
    return ll, d_eta, d_log_r


def _best(results):
    finite = [result for result in results if np.isfinite(result.fun)]
    if not finite:
        raise RuntimeError("No finite time-varying dispersion fit.")
    return min((result for result in finite if result.success), key=lambda res: res.fun,
               default=min(finite, key=lambda res: res.fun))


def fit_shared_curve(y, t, p, offset, design, seed_null, tau_bounds, kappa,
                     max_iter, ftol, gtol, n_starts, grid_size, warm_start):
    centered = t - .5
    options = {"maxiter": max_iter, "ftol": ftol, "gtol": gtol}

    def null_loss(x):
        eta = design @ x[2:] + offset
        ll, de, dr = _nb_terms(y, np.clip(eta, -MAX_ETA, MAX_ETA), x[0] + x[1] * centered)
        gradient = np.r_[dr.sum(), dr @ centered, design.T @ (de * (np.abs(eta) < MAX_ETA))]
        return -ll.sum(), -gradient

    bounds = [LOG_R_LIMITS, (-SLOPE_LIMIT, SLOPE_LIMIT)] + [(None, None)] * design.shape[1]
    seeds = [np.r_[np.log(seed_null.r), slope, seed_null.beta] for slope in (-1., 0., 1.)]
    if warm_start is not None:
        seeds.append(np.r_[np.log(warm_start.r_null), warm_start.log_r_slope, warm_start.beta])
    h0 = _best(minimize(null_loss, x, method="L-BFGS-B", jac=True, bounds=bounds,
                        options=options) for x in seeds)
    intercept, slope = h0.x[:2]
    beta = h0.x[2:]
    baseline = np.clip(design @ beta + offset, -MAX_ETA, MAX_ETA)

    def alternative_loss(x):
        tau, d1, d2, r0, r1 = x
        elapsed = t - tau
        sigmoid = expit(kappa * elapsed)
        activation = np.where(elapsed > 0, 2 * sigmoid - 1, 0.)
        d_gate = np.where(elapsed > 0, -2 * kappa * sigmoid * (1 - sigmoid), 0.)
        mixture_gate = expit(BRANCH_TRANSITION_SLOPE * elapsed)
        q = np.clip(.5 + mixture_gate * (p[:, 0] - .5), EPS, 1 - EPS)
        dq = -BRANCH_TRANSITION_SLOPE * mixture_gate * (1 - mixture_gate) * (p[:, 0] - .5)
        eta = baseline + np.array([d1, d2])[:, None] * activation
        ll, de, dr = _nb_terms(y, eta, r0 + r1 * centered)
        terms = ll + np.stack((np.log(q), np.log1p(-q)))
        mixture = logsumexp(terms, axis=0)
        weights = np.exp(terms - mixture)
        de *= weights
        dr *= weights
        grad_tau = np.sum((d1 * de[0] + d2 * de[1]) * d_gate
                          + dq * (weights[0] / q - weights[1] / (1 - q)))
        return -mixture.sum(), -np.r_[grad_tau, de @ activation, dr.sum(), dr.sum(axis=0) @ centered]

    lo, hi = tau_bounds
    grid = np.linspace(lo, hi, grid_size)
    # The published comparison uses both effect directions at four starting times.
    times = [lo, *np.clip([.29, .55, .73], lo, hi)] if grid_size == 9 else list(grid)
    times = list(dict.fromkeys([*times, *grid]))
    seeds = [(time, a, b) for time in times for a, b in ((1., -2.5), (-2.5, 1.))][:n_starts]
    if warm_start is not None:
        seeds.append((np.clip(warm_start.tau, lo, hi), warm_start.delta1, warm_start.delta2))
    alt_bounds = [tau_bounds, (DELTA_MIN, DELTA_MAX), (DELTA_MIN, DELTA_MAX),
                  (intercept, intercept), (slope, slope)]
    h1 = _best(minimize(alternative_loss, np.r_[x, intercept, slope], method="L-BFGS-B", jac=True,
                        bounds=alt_bounds, options={**options, "maxls": 40}) for x in seeds)
    r_mid = float(np.exp(intercept))
    null = NullFit(beta, r_mid, -h0.fun, h0.success, str(h0.message))
    alt = AlternativeFit(*h1.x[:3], r_mid, -h1.fun, h1.nit, h1.success, str(h1.message))
    return null, alt, float(slope)
