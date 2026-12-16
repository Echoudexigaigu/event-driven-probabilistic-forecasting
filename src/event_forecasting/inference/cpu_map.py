"""CPU MAP reference for the existing static team GLMs.

Analytic gradients, exact marginal goal likelihood, and optional match-level
shot observation masks. Parameter layout and Gaussian priors mirror glm.py.
No PyTorch dependency; this is a separate inference path, not a change to Adam.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln

MODELS = ("M0", "M1", "M2G", "M2", "M3", "M4G", "M4")
OVER = {"M3", "M4G", "M4"}
COUPLED = {"M2G", "M2", "M4G", "M4"}


@dataclass
class Data:
    x: np.ndarray
    goals: np.ndarray
    shots: np.ndarray

    @property
    def n(self):
        return len(self.goals) // 2


def encode(frame, teams):
    """Use the training-only vocabulary; unseen teams have zero effects."""
    lookup = {name: i for i, name in enumerate(teams)}
    t = len(teams)
    if not t:
        raise ValueError("Empty training vocabulary")
    ids = np.array([[lookup.get(name, t) for name in frame[col]]
                    for col in ("home_team", "away_team")]).T
    contrasts = np.vstack([np.eye(t) - 1 / t, np.zeros((1, t))])
    x = np.column_stack([np.ones(2 * len(frame)),
                         np.tile([1., 0.], len(frame)),
                         contrasts[ids.ravel()],
                         -contrasts[ids[:, ::-1].ravel()],
                         np.zeros(2 * len(frame))])
    g = frame[["home_goals", "away_goals"]].to_numpy(float).ravel()
    s = frame[["home_shots", "away_shots"]].to_numpy(float).ravel()
    return Data(x, g, s)


def parameters(model, d, std):
    blocks = 2 if model in COUPLED or model == "M1" else 1
    w = np.zeros((blocks, d))
    if model in COUPLED:
        w[0, 0], w[1, 0] = np.log(12.), -2.
    elif model == "M1":
        w[1, 0] = np.log(12.)
    center = np.zeros_like(w)
    if model in OVER:
        w[0, -1] = center[0, -1] = np.log(10.)
    scale = np.full_like(w, std)
    scale[:, 0], scale[:, -1] = 3., 2.
    return w, center, scale


def count_terms(y, eta, klog=None):
    """Return log PMF and derivatives wrt eta and log shape."""
    if klog is None:
        rate = np.exp(eta)
        return y * eta - rate - gammaln(y + 1), y - rate, np.zeros_like(y)
    k = np.exp(klog)
    den = np.logaddexp(klog, eta)
    p = expit(eta - klog)
    ll = (gammaln(y + k) - gammaln(k) - gammaln(y + 1)
          + k * (klog - den) + y * (eta - den))
    return ll, y - (k + y) * p, k * (
        digamma(y + k) - digamma(k) + klog - den + p) - y * (1 - p)


def goal_logpmf(model, w, data):
    eta = data.x @ w[0]
    if model in COUPLED:
        eta -= np.logaddexp(0., -(data.x @ w[1]))
    return count_terms(data.goals, eta, w[0, -1] if model in OVER else None)[0]


def objective(model, data, std, observed=None):
    """Normalized negative log joint and exact gradient.

    observed is a Boolean per-match mask; observed=False marginalizes shots.
    Only observed shot entries are accessed, so missing shots may be NaN.
    M2G/M4G ignore all shots; M0/M1/M3 retain their original definitions.
    """
    if model not in MODELS or not np.isfinite(std) or std <= 0 or data.n == 0:
        raise ValueError("Invalid model, prior or data")
    if observed is not None and model not in {"M2", "M4"}:
        raise ValueError("Partial observation applies to M2/M4 only")
    if observed is None:
        observed = np.full(data.n, model in {"M1", "M2", "M4"}, dtype=bool)
    observed = np.asarray(observed)
    if observed.shape != (data.n,) or observed.dtype != bool:
        raise ValueError("Expected Boolean mask with one entry per match")
    o = np.repeat(observed, 2)
    x, g, s = data.x, data.goals, data.shots
    if not np.isfinite(g).all() or (g < 0).any() or (g != np.floor(g)).any():
        raise ValueError("Invalid goal counts")
    if (not np.isfinite(s[o]).all() or (s[o] < g[o]).any()
            or (s[o] != np.floor(s[o])).any()):
        raise ValueError("Invalid observed shots")
    xo, go, so = x[o], g[o], s[o]
    xu, gu = x[~o], g[~o]
    start, center, scale = parameters(model, x.shape[1], std)
    invvar = 1 / scale**2
    prior_const = np.log(scale).sum() + start.size / 2 * np.log(2 * np.pi)
    binom_const = gammaln(so + 1) - gammaln(go + 1) - gammaln(so - go + 1)

    def fun(flat):
        w = flat.reshape(start.shape)
        grad = np.zeros_like(w)
        k = w[0, -1] if model in OVER else None
        ll = 0.
        if model in COUPLED:
            # Marginal goal terms for unobserved shots, joint terms otherwise.
            a, b = xu @ w[0], xu @ w[1]
            l, da, dk = count_terms(gu, a - np.logaddexp(0., -b), k)
            ll += l.sum()
            grad[0] += xu.T @ da
            grad[0, -1] += dk.sum()
            grad[1] += xu.T @ (da * expit(-b))
            a, b = xo @ w[0], xo @ w[1]
            l, da, dk = count_terms(so, a, k)
            ll += l.sum()
            grad[0] += xo.T @ da
            grad[0, -1] += dk.sum()
            ll += (binom_const - go * np.logaddexp(0., -b)
                   - (so - go) * np.logaddexp(0., b)).sum()
            grad[1] += xo.T @ (go - so * expit(b))
        else:
            l, da, dk = count_terms(g, x @ w[0], k)
            ll += l.sum()
            grad[0] += x.T @ da
            grad[0, -1] += dk.sum()
            if model == "M1":
                l, da, _ = count_terms(s, x @ w[1])
                ll += l.sum()
                grad[1] += x.T @ da
        diff = w - center
        value = (-ll + .5 * (diff**2 * invvar).sum() + prior_const) / data.n
        return value, ((-grad + diff * invvar) / data.n).ravel()

    return start, fun


def fit(model, data, std, observed=None, maxiter=1200, tol=1e-3):
    start, fun = objective(model, data, std, observed)
    # Wide numerical guardrails; flag any active bound in diagnostics.
    bounds = [(-15., 15.)] * start.size
    if model in OVER:
        bounds[start.shape[1] - 1] = (-8., 12.)
    opt = minimize(fun, start.ravel(), jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": maxiter, "gtol": min(tol / 100, 1e-6),
                            "ftol": 1e-12, "maxls": 40})
    w = opt.x.reshape(start.shape)
    val, grad = fun(opt.x)
    blocks = np.linalg.norm(grad.reshape(start.shape), axis=1)
    criterion = blocks.max() if model == "M1" else np.linalg.norm(grad)
    bound = any(min(v - lo, hi - v) < 1e-6 for v, (lo, hi) in zip(opt.x, bounds))
    return w, dict(iterations=int(opt.nit), evaluations=int(opt.nfev),
                   criterion=float(criterion), converged=bool(criterion <= tol and not bound),
                   optimizer_success=bool(opt.success), bound_hit=bool(bound),
                   neg_log_joint_per_match=float(val), message=str(opt.message))
