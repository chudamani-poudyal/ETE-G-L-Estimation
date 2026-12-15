"""
functions.py
============

Core functions for

    A. Issoufou Anaroua and C. Poudyal,
    "Flexible L-Estimation of the Enriched Truncated Exponentiated
    Generalized Family of Distributions."

Contents
--------
1. Integration grid on (0, 1) (Appendix B).
2. ETELL and ETELN distributions: cdf, log-density, quantile function,
   random generation, VaR and CTE (Sections 2.1-2.2).
3. Kumaraswamy weight functions J(a, b) and the normalized sample
   weights w_{i,j} of Eq. (11) (Section 3.2).
4. Population L-moments, the functions kappa(beta) (Strategy I) and
   rho(beta) (Strategy II) (Sections 3.4-3.5).
5. Asymptotic covariance of the L-estimators, Fisher information,
   ARE, influence functions and gross-error sensitivities
   (Sections 3.6 and 4.2).
6. Estimators: Strategy I, Strategy II and the MLE (Sections 2.3, 3.4,
   3.5 and Appendix B), including a vectorized table-based Strategy I
   fitter used in the simulation studies.
7. Goodness-of-fit statistics D_n (Kolmogorov-Smirnov) and W_n
   (Cramer-von Mises) (Appendix B.6).

Notation
--------
``model`` is ``"ll"`` for the ETELL model (logistic baseline G_0) and
``"ln"`` for the ETELN model (normal baseline G_0).
With c = 2^beta - 1 and ubar = 1 - u, Lemma 1 gives
log(Q(u) / theta) = Y_beta(u) / alpha, where

    pi_beta(u) = (1 + c ubar)^(-1/beta),   Y_beta(u) = G_0^{-1}(pi_beta(u)).

All functions assume beta != 0; the value beta = 0 is the limit
c / beta -> log 2 and is never evaluated by the scripts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import expit, log_ndtr, ndtri
from scipy.stats import norm

MODELS = ("ll", "ln")
MODEL_NAMES = {"ll": "ETELL", "ln": "ETELN"}

# Search interval for beta used throughout the paper (Section 4.4).
BETA_LOW, BETA_HIGH = -15.0, 3.5


# ---------------------------------------------------------------------------
# 1. Integration grid (Appendix B)
# ---------------------------------------------------------------------------
# u = 1 / (1 + exp(-z)) on z in [-45, 45] with 180,001 points.  The grid
# resolves u and 1 - u down to about 1e-19 without cancellation, which is
# needed for weights with 1/2 < b < 1 (Section 4.1).  Integrals over u are
# computed as integrals over z with du = u (1 - u) dz.

Z = np.linspace(-45.0, 45.0, 180001)
U = expit(Z)                     # u
S = expit(-Z)                    # 1 - u, accurate near u = 1
DU = U * S                       # du / dz
LOGU = -np.log1p(np.exp(-Z))     # log u, accurate near u = 0


def trap(y, x=Z):
    """Trapezoidal rule on the grid (integral over u of y, with y already
    multiplied by DU when integrating with respect to u)."""
    return np.trapezoid(y, x)


def cumtrap(y, x=Z):
    """Cumulative trapezoidal rule on the grid, starting at 0."""
    out = np.zeros_like(y)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


# ---------------------------------------------------------------------------
# 2. ETELL and ETELN distributions
# ---------------------------------------------------------------------------

def _c(beta):
    return 2.0 ** beta - 1.0


def Y_beta(model, beta):
    """Y_beta(u) on the integration grid (Lemma 1)."""
    c = _c(beta)
    if model == "ll":
        # logit(pi) = -log((1 + c ubar)^(1/beta) - 1)
        return -np.log(np.expm1(np.log1p(c * S) / beta))
    # Phi^{-1}(pi), computed from the upper tail 1 - pi
    return -ndtri(-np.expm1(-np.log1p(c * S) / beta))


def dY_beta_du(model, beta):
    """Derivative of Y_beta(u) with respect to u on the grid."""
    c = _c(beta)
    eta = 1.0 + c * S
    if model == "ll":
        g = np.expm1(np.log1p(c * S) / beta)
        return (c / beta) * eta ** (1.0 / beta - 1.0) / g
    return (c / beta) * eta ** (-1.0 / beta - 1.0) / norm.pdf(Y_beta("ln", beta))


def _Y_from_tail(model, beta, ubar):
    """Y_beta at u = 1 - ubar for arbitrary arrays ubar in (0, 1]."""
    c = _c(beta)
    l1 = np.log1p(c * ubar) / beta
    if model == "ll":
        return -np.log(np.expm1(l1))
    return -ndtri(-np.expm1(-l1))


def cdf(model, x, alpha, beta, theta):
    """Distribution function F(x), x > theta (Eq. (1))."""
    x = np.asarray(x, float)
    c = _c(beta)
    if model == "ll":
        return (2.0 ** beta - (1.0 + (theta / x) ** alpha) ** beta) / c
    return (2.0 ** beta - np.exp(-beta * log_ndtr(alpha * np.log(x / theta)))) / c


def logpdf(model, x, alpha, beta, theta):
    """Log-density log f(x), x > theta."""
    x = np.asarray(x, float)
    c = _c(beta)
    if model == "ll":
        r = (theta / x) ** alpha
        return (np.log(alpha * beta / c) - np.log(x) + alpha * np.log(theta / x)
                + (beta - 1.0) * np.log1p(r))
    z = alpha * np.log(x / theta)
    return (np.log(alpha * beta / c) - np.log(x) + norm.logpdf(z)
            - (beta + 1.0) * log_ndtr(z))


def loglik(x, theta, model, alpha, beta):
    """Log-likelihood of a sample."""
    return np.sum(logpdf(model, x, alpha, beta, theta))


def quantile(model, u, alpha, beta, theta):
    """Quantile function Q(u) = theta exp(Y_beta(u) / alpha) (Lemma 1)."""
    u = np.asarray(u, float)
    c = _c(beta)
    if model == "ll":
        return theta * ((2.0 ** beta - c * u) ** (1.0 / beta) - 1.0) ** (-1.0 / alpha)
    return theta * np.exp(ndtri((2.0 ** beta - c * u) ** (-1.0 / beta)) / alpha)


def rvs(model, size, alpha, beta, theta, rng):
    """Random sample by inverse transform sampling."""
    return quantile(model, rng.uniform(size=size), alpha, beta, theta)


def value_at_risk(model, p, alpha, beta, theta):
    """VaR_p = Q(p) (Eq. (8))."""
    return float(quantile(model, p, alpha, beta, theta))


def cte(model, p, alpha, beta, theta):
    """CTE_p = (1 - p)^{-1} int_p^1 Q(u) du (Eq. (8)).

    The substitution 1 - u = e^{-t} gives
        CTE_p = theta / (1 - p) int_{-log(1-p)}^infty exp(-t + Y_beta(1 - e^{-t}) / alpha) dt,
    evaluated by adaptive quadrature on [-log(1 - p), 700] in log space
    (Appendix B.6).  For the ETELL model CTE_p is infinite when alpha <= 1.
    """
    if model == "ll" and alpha <= 1.0:
        return np.inf
    integrand = lambda t: np.exp(np.log(theta) - t
                                 + _Y_from_tail(model, beta, np.exp(-t)) / alpha)
    val, _ = quad(integrand, -np.log(1.0 - p), 700.0, limit=1000)
    return val / (1.0 - p)


# ---------------------------------------------------------------------------
# 3. Kumaraswamy weights (Section 3.2)
# ---------------------------------------------------------------------------

def kumaraswamy_J(a, b):
    """J(u) = a b u^(a-1) (1 - u^a)^(b-1) on the integration grid."""
    one_minus_ua = -np.expm1(a * LOGU)
    return a * b * np.exp((a - 1.0) * LOGU) * one_minus_ua ** (b - 1.0)


def kumaraswamy_weights(n, a, b, normalize=True):
    """Sample weights c_{n,i} = J(i / (n + 1)), i = 1, ..., n.

    With ``normalize=True`` (default) they are divided by their sum, which
    gives the normalized weights w_{i,j} of Eq. (11).
    """
    u = np.arange(1, n + 1) / (n + 1)
    w = a * b * u ** (a - 1.0) * (1.0 - u ** a) ** (b - 1.0)
    return w / w.sum() if normalize else w


# ---------------------------------------------------------------------------
# 4. Population L-moments, kappa and rho (Sections 3.4-3.5)
# ---------------------------------------------------------------------------

def kappa_pop(model, beta, J):
    """Strategy I population quantities for weight J on the grid.

    Returns (kappa(beta), m_1(beta), v(beta)) with
    m_k = int J Y_beta^k du, v = m_2 - m_1^2 and kappa = m_1 / sqrt(v).
    """
    y = Y_beta(model, beta)
    m1 = trap(J * y * DU)
    v = trap(J * y * y * DU) - m1 * m1
    return m1 / np.sqrt(v), m1, v


def rho_pop(model, beta, J1, J2):
    """Strategy II ratio rho(beta) = m^{(2)}(beta) / m^{(1)}(beta)."""
    y = Y_beta(model, beta)
    return trap(J2 * y * DU) / trap(J1 * y * DU)


def _H(model, alpha, beta, theta=1.0):
    """H_1(u) = log Q(u) and its derivative on the grid."""
    return (np.log(theta) + Y_beta(model, beta) / alpha,
            dY_beta_du(model, beta) / alpha)


def _design(model, alpha, beta, strategy, weights, theta=1.0):
    """(J_j, H_j, H_j') for j = 1, 2.

    strategy "I":  weights = [(a, b)]; h_1 = log, h_2 = log^2, common J.
    strategy "II": weights = [(a1, b1), (a2, b2)]; h = log, J_1 and J_2.
    """
    h, dh = _H(model, alpha, beta, theta)
    if strategy == "I":
        J = kumaraswamy_J(*weights[0])
        return [(J, h, dh), (J, h * h, 2.0 * h * dh)]
    J1, J2 = kumaraswamy_J(*weights[0]), kumaraswamy_J(*weights[1])
    return [(J1, h, dh), (J2, h, dh)]


def population_L_moments(model, alpha, beta, strategy, weights, theta=1.0):
    """mu_j(alpha, beta) = int J_j H_j du, j = 1, 2."""
    return np.array([trap(J * H * DU)
                     for J, H, _ in _design(model, alpha, beta, strategy, weights, theta)])


# ---------------------------------------------------------------------------
# 5. Asymptotic covariance, Fisher information, ARE, influence functions
# ---------------------------------------------------------------------------

def psi_functions(model, alpha, beta, strategy, weights, theta=1.0):
    """psi_j(t) = int_0^t u J_j dH_j - int_t^1 (1 - u) J_j dH_j on the grid.

    IF(x; mu_j, F) = psi_j(F(x)) (Section 4.2).
    """
    out = []
    for J, _, dH in _design(model, alpha, beta, strategy, weights, theta):
        A = cumtrap(U * J * dH * DU)
        B = cumtrap(S * J * dH * DU)
        out.append(A - (B[-1] - B))
    return np.array(out)


def jacobian(model, alpha, beta, strategy, weights, theta=1.0, eps=1e-5):
    """M = d mu / d(alpha, beta) by central differences."""
    m = lambda a, b: population_L_moments(model, a, b, strategy, weights, theta)
    d_alpha = (m(alpha * (1 + eps), beta) - m(alpha * (1 - eps), beta)) / (2 * alpha * eps)
    d_beta = (m(alpha, beta + eps) - m(alpha, beta - eps)) / (2 * eps)
    return np.column_stack([d_alpha, d_beta])


def asymptotic_covariance(model, alpha, beta, strategy, weights, theta=1.0):
    """S_L = D Sigma D^T with D = M^{-1} (Eq. (19)).

    Returns (S_L, Sigma, D, psi).  Sigma is computed as int psi_j psi_k du,
    which equals the double integral of Eq. (18).
    """
    P = psi_functions(model, alpha, beta, strategy, weights, theta)
    Sigma = np.array([[trap(P[i] * P[k] * DU) for k in range(2)] for i in range(2)])
    D = np.linalg.inv(jacobian(model, alpha, beta, strategy, weights, theta))
    return D @ Sigma @ D.T, Sigma, D, P


def fisher_information(model, alpha, beta, theta=1.0):
    """Fisher information I(alpha, beta) from the analytic scores (Section 2.3).

    Returns (I, S_alpha, S_beta), the scores evaluated on the grid.
    """
    L = Y_beta(model, beta) / alpha                     # log(x / theta)
    xi = 1.0 / beta - 2.0 ** beta * np.log(2.0) / _c(beta)
    if model == "ll":
        r = np.exp(-alpha * L)
        s_a = 1.0 / alpha - L - (beta - 1.0) * r * L / (1.0 + r)
        s_b = xi + np.log1p(r)
    else:
        z = alpha * L
        mills = np.exp(norm.logpdf(z) - log_ndtr(z))
        s_a = 1.0 / alpha - z * L - (beta + 1.0) * mills * L
        s_b = xi - log_ndtr(z)
    I = np.array([[trap(s_a * s_a * DU), trap(s_a * s_b * DU)],
                  [trap(s_a * s_b * DU), trap(s_b * s_b * DU)]])
    return I, s_a, s_b


def are(model, alpha, beta, strategy, weights, theta=1.0):
    """ARE = {det I^{-1} / det S_L}^{1/2} (Eq. (20)).

    Only meaningful when min_j b_j > 1/2 (Theorem 2); for b_j <= 1/2 the
    paper reports ARE = 0.
    """
    I, _, _ = fisher_information(model, alpha, beta, theta)
    S_L = asymptotic_covariance(model, alpha, beta, strategy, weights, theta)[0]
    return float(np.sqrt(1.0 / np.linalg.det(I) / np.linalg.det(S_L)))


def influence_functions(model, alpha, beta, strategy, weights, theta=1.0):
    """IF(x; theta_L, F) = D psi(F(x)) on the grid; row 0 alpha, row 1 beta."""
    _, _, D, P = asymptotic_covariance(model, alpha, beta, strategy, weights, theta)
    return D @ P


def gross_error_sensitivities(model, alpha, beta, strategy, weights, theta=1.0):
    """(gamma*_alpha, gamma*_beta, gamma*_s, IF) (Section 4.2).

    The suprema are taken over the grid; they are finite only when
    min_j b_j > 1 (Theorem 3).
    """
    S_L, _, D, P = asymptotic_covariance(model, alpha, beta, strategy, weights, theta)
    IF = D @ P
    ss = np.sqrt(np.einsum("it,ij,jt->t", IF, np.linalg.inv(S_L), IF))
    return float(np.abs(IF[0]).max()), float(np.abs(IF[1]).max()), float(ss.max()), IF


def mle_influence_functions(model, alpha, beta, theta=1.0):
    """IF of the MLE, I^{-1} (S_alpha, S_beta)^T, on the grid."""
    I, s_a, s_b = fisher_information(model, alpha, beta, theta)
    return np.linalg.inv(I) @ np.vstack([s_a, s_b])


# ---------------------------------------------------------------------------
# 6. Estimators
# ---------------------------------------------------------------------------

@dataclass
class Fit:
    """Result of an estimator: alpha, beta and whether a root was found."""
    alpha: float
    beta: float
    root_found: bool = True


def _beta_search_grid(low, high):
    return np.concatenate([np.linspace(low, -0.01, 60), np.linspace(0.01, high, 40)])


def fit_strategy1(x, theta, model, a, b, low=BETA_LOW, high=BETA_HIGH):
    """Strategy I L-estimator (Section 3.4) with common weight J(a, b),
    h_1 = log(x / theta) and h_2 = log^2(x / theta).

    beta_hat solves kappa(beta) = kappa_hat (Eq. (22)) on [low, high]:
    the first sign change on a grid is refined by Brent's method.  If there
    is no root, beta_hat minimizes |kappa(beta) - kappa_hat| and
    ``root_found`` is False (Appendix B).  Then alpha_hat = {v(beta_hat) / Delta_hat}^{1/2}.
    """
    x = np.sort(np.asarray(x, float))
    w = kumaraswamy_weights(len(x), a, b)
    L = np.log(x / theta)
    m1, m2 = w @ L, w @ (L * L)
    delta = m2 - m1 ** 2
    kappa_hat = m1 / np.sqrt(delta)
    J = kumaraswamy_J(a, b)
    f = lambda be: kappa_pop(model, be, J)[0] - kappa_hat
    grid = _beta_search_grid(low, high)
    vals = np.array([f(g) for g in grid])
    idx = np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    if len(idx) == 0:
        g0 = grid[np.argmin(np.abs(vals))]
        beta = minimize_scalar(lambda q: abs(f(q)),
                               bounds=(max(low, g0 - 1), min(high, g0 + 1)),
                               method="bounded").x
        root = False
    else:
        i = idx[0]
        beta = brentq(f, grid[i], grid[i + 1], xtol=1e-10)
        root = True
    v = kappa_pop(model, beta, J)[2]
    return Fit(float(np.sqrt(v / delta)), float(beta), root)


def fit_strategy2(x, theta, model, w1, w2, low=BETA_LOW, high=BETA_HIGH):
    """Strategy II L-estimator (Section 3.5) with h = log(x / theta) and
    weights J_1 = J(*w1), J_2 = J(*w2).

    beta_hat solves rho(beta) = rho_hat (Eq. (25)); if there is no root on
    [low, high], the grid point minimizing |rho(beta) - rho_hat| is used and
    ``root_found`` is False.  Then alpha_hat = m^{(1)}(beta_hat) / mu_hat_1.
    """
    x = np.sort(np.asarray(x, float))
    n = len(x)
    L = np.log(x) - np.log(theta)
    mu1 = kumaraswamy_weights(n, *w1) @ L
    mu2 = kumaraswamy_weights(n, *w2) @ L
    rho_hat = mu2 / mu1
    J1, J2 = kumaraswamy_J(*w1), kumaraswamy_J(*w2)
    f = lambda be: rho_pop(model, be, J1, J2) - rho_hat
    grid = _beta_search_grid(low, high)
    vals = np.array([f(g) for g in grid])
    idx = np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    if len(idx) == 0:
        beta, root = grid[np.argmin(np.abs(vals))], False
    else:
        i = idx[0]
        beta, root = brentq(f, grid[i], grid[i + 1], xtol=1e-10), True
    m1 = trap(J1 * Y_beta(model, beta) * DU)
    return Fit(float(m1 / mu1), float(beta), root)


def _negloglik(p, x, theta, model):
    """Negative log-likelihood in (log alpha, beta); beta = 0 is replaced by
    1e-8.  Floating-point warnings far from the optimum are suppressed; the
    returned value is left unchanged so that results are reproduced exactly."""
    beta = p[1] if abs(p[1]) > 1e-8 else 1e-8
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return -loglik(x, theta, model, np.exp(p[0]), beta)


def fit_mle(x, theta, model):
    """Unrestricted MLE: Nelder-Mead on (log alpha, beta) from 21 starting
    values; the fit with the largest log-likelihood is returned."""
    x = np.asarray(x, float)
    best = None
    for b0 in (-3, -1, -0.3, 0.3, 1, 3, 8):
        for a0 in (0.3, 1, 2):
            r = minimize(_negloglik, [np.log(a0), b0], args=(x, theta, model),
                         method="Nelder-Mead",
                         options=dict(xatol=1e-9, fatol=1e-10, maxiter=20000))
            if best is None or r.fun < best.fun:
                best = r
    return Fit(float(np.exp(best.x[0])), float(best.x[1]))


class Strategy1Table:
    """Vectorized Strategy I fitter for Monte Carlo studies.

    kappa(beta) and v(beta) are tabulated once on a fine beta grid over
    [-15, 3.5] (1,500 + 700 points).  Since kappa is strictly decreasing on
    this interval (Proposition 4 and Section 4.4), beta_hat is obtained by
    linear interpolation of the inverse.  A sample whose kappa_hat lies
    outside the range of kappa has no root; its kappa_hat is clipped to the
    range, i.e. beta_hat is set to the nearer end of the interval.
    """

    def __init__(self, model, a, b, low=BETA_LOW, high=BETA_HIGH):
        self.a, self.b = a, b
        J = kumaraswamy_J(a, b)
        bet = np.concatenate([np.linspace(low, -0.005, 1500), np.linspace(0.005, high, 700)])
        k = np.empty_like(bet)
        v = np.empty_like(bet)
        for i, be in enumerate(bet):
            k[i], _, v[i] = kappa_pop(model, be, J)
        # increasing kappa for np.interp
        self.kappa, self.beta, self.v = k[::-1], bet[::-1], v[::-1]

    def fit(self, X, theta=1.0):
        """X: array (R, n) of sorted samples.  Returns (alpha, beta, no_root)."""
        w = kumaraswamy_weights(X.shape[1], self.a, self.b)
        L = np.log(X / theta)
        m1, m2 = L @ w, (L * L) @ w
        delta = m2 - m1 ** 2
        kh = m1 / np.sqrt(delta)
        no_root = (kh < self.kappa[0]) | (kh > self.kappa[-1])
        kc = np.clip(kh, self.kappa[0], self.kappa[-1])
        beta = np.interp(kc, self.kappa, self.beta)
        alpha = np.sqrt(np.interp(kc, self.kappa, self.v) / delta)
        return alpha, beta, no_root


# ---------------------------------------------------------------------------
# 7. Goodness of fit (Appendix B.6)
# ---------------------------------------------------------------------------

def gof_statistics(x, model, alpha, beta, theta):
    """KS statistic D_n and CvM statistic W_n of a fitted model (Stephens, 1974)."""
    xs = np.sort(np.asarray(x, float))
    n = len(xs)
    F = cdf(model, xs, alpha, beta, theta)
    i = np.arange(1, n + 1)
    D = max(np.max(i / n - F), np.max(F - (i - 1) / n))
    W = 1.0 / (12 * n) + np.sum((F - (2 * i - 1) / (2 * n)) ** 2)
    return float(D), float(W)
