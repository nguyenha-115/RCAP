"""Robust constrained average-reward MDPs (RCAMDP) under (s,a)-rectangular TV uncertainty.

Core numerical routines used by all experiments.
TV distance convention: TV(p,q) = 0.5 * ||p - q||_1, ball radius sigma in [0,1].
"""
import numpy as np


# ---------------------------------------------------------------------------
# Robust TV backup: f_{P_sa}(h) = min_{Q: TV(Q,P_sa)<=sigma} Q h, exact (greedy LP solution)
# ---------------------------------------------------------------------------
def robust_backup(P, h, sigma):
    """P: (S,A,S), h: (S,). Returns f (S,A) and worst-case kernel W (S,A,S)."""
    if sigma <= 0:
        return P @ h, P
    order = np.argsort(-h, kind="stable")          # descending values
    Ps = P[:, :, order]
    cum_before = np.cumsum(Ps, axis=-1) - Ps
    remove = np.clip(sigma - cum_before, 0.0, Ps)    # take sigma mass from the highest-valued states
    Ws = Ps - remove
    Ws[:, :, -1] += remove.sum(-1)                   # ...and put it on the lowest-valued state
    W = np.empty_like(P)
    W[:, :, order] = Ws
    return W @ h, W


def policy_eval(P, R, pi, sigma, h0=None, tol=1e-9, maxit=200000):
    """Robust relative value iteration for a fixed stationary policy.
    Returns robust gain g, bias h (h[0]=0), worst kernel W, and #iterations."""
    S = P.shape[0]
    h = np.zeros(S) if h0 is None else h0.copy()
    for k in range(maxit):
        f, W = robust_backup(P, h, sigma)
        Th = (pi * (R + f)).sum(1)
        d = Th - h
        if d.max() - d.min() < tol:
            break
        h = Th - Th[0]
    g = 0.5 * (d.max() + d.min())
    return g, h - h[0], W, k + 1


def span(x):
    return float(x.max() - x.min())


def softmax(theta):
    z = theta - theta.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def advantage(R, W, h, g, pi):
    Q = R + W @ h - g
    return Q - (pi * Q).sum(1, keepdims=True)


# ---------------------------------------------------------------------------
# Planner: robust augmented-Lagrangian natural policy gradient with multi-start (RAL-NPG)
# ---------------------------------------------------------------------------
def _plan_single(P, R, U, sigma, tau, T, eta, rho, beta, theta0, constrained):
    theta = theta0.copy()
    hR = hU = None
    best = None; least_bad = None; Hmax = 0.0; mu = 0.0
    for t in range(T):
        pi = softmax(theta)
        gR, hR, WR, _ = policy_eval(P, R, pi, sigma, hR, tol=1e-8)
        gU, hU, WU, _ = policy_eval(P, U, pi, sigma, hU, tol=1e-8)
        Hmax = max(Hmax, span(hR), span(hU))
        if (not constrained or gU >= tau) and (best is None or gR > best[0]):
            best = (gR, gU, pi.copy())
        if least_bad is None or gU > least_bad[1]:
            least_bad = (gR, gU, pi.copy())
        aR = advantage(R, WR, hR, gR, pi)
        if constrained:
            c = max(0.0, mu + rho * (tau - gU))
            aU = advantage(U, WU, hU, gU, pi)
            theta += eta * (aR + c * aU) / (1.0 + c)
            mu = max(0.0, mu + beta * (tau - gU))
        else:
            theta += eta * aR
    return best, least_bad, Hmax


def plan(P, R, U, sigma, tau, T=400, eta=1.0, rho=50.0, beta=2.0, starts=6, constrained=True, seed=0):
    """Approximately solve  max_pi g_R^pi(sigma)  s.t.  g_U^pi(sigma) >= tau  over stationary policies
    on model P. Non-convex in general, hence multi-start. Returns best feasible iterate found."""
    S, A = R.shape
    rng = np.random.default_rng(seed)
    best = None; least_bad = None; Hmax = 0.0
    for k in range(starts):
        th0 = np.zeros((S, A)) if k == 0 else 2.0 * rng.standard_normal((S, A))
        b, lb, H = _plan_single(P, R, U, sigma, tau, T, eta, rho, beta, th0, constrained)
        Hmax = max(Hmax, H)
        if b is not None and (best is None or b[0] > best[0]):
            best = b
        if least_bad is None or lb[1] > least_bad[1]:
            least_bad = lb
    feasible = best is not None
    if not feasible:
        best = least_bad
    return dict(gR=best[0], gU=best[1], pi=best[2], Hhat=Hmax, feasible=feasible)


# ---------------------------------------------------------------------------
# Threshold margins (environments and sampling live in data/generate.py)
# ---------------------------------------------------------------------------
def eta_l1(S, A, N, delta=0.1):
    """Max TV deviation bound (Weissman et al. 2003), union over (s,a)."""
    return np.sqrt((S * np.log(2) + np.log(S * A / delta)) / (2 * N))


def eta_hoeff(S, A, N, delta=0.1):
    """Practical (fixed-function) calibration: drops the S*log2 term."""
    return np.sqrt(np.log(S * A / delta) / (2 * N))
