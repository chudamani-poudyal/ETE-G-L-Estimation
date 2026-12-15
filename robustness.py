"""
robustness.py
=============

Influence functions, gross-error sensitivities and the numerical checks of
Sections 4.2-4.4, at (alpha, beta, theta) = (2, 0.5, 1).

    python robustness.py

Writes ``results/robustness.json`` with

* Table 3: ARE, gamma*_alpha, gamma*_beta and gamma*_s of Strategy I
  (gamma* = infinity when the influence function is unbounded, b <= 1,
  Theorem 3);
* Corollary 1: the first entry of g^T I^{-1} for the MLE of log VaR_p,
  p in {0.99, 0.995} (Appendix A, proof of Corollary 1);
* Section 4.4: Condition (S) on [-10, 3.5]; the location beta_min(J) of
  the minimum of kappa(beta) and whether kappa is strictly decreasing from
  beta = -12 up to beta_min(J); the sign change of rho'(beta) for
  J_1 = J(1, 1), J_2 = J(a, 2).

Figure 1 (influence functions) is drawn by ``tables_figures.py``.
Run time: about 15 minutes (Condition (S) and beta_min dominate).
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.optimize import minimize_scalar

import are as ARE
import functions as F

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA0, BETA0, THETA0 = 2.0, 0.5, 1.0

TABLE3_UNBOUNDED = [(1, 1), (2, 0.8)]
TABLE3_BOUNDED = [(1, 1.3), (1.3, 1.6), (1.25, 2), (1, 2), (0.8, 2), (5, 5),
                  (1.35, 3.5), (1.15, 4), (4, 12), (1.25, 9)]


# ---------------------------------------------------------------------------
# Table 3
# ---------------------------------------------------------------------------

def table3(model):
    rows = {"MLE": dict(are=1.0, gamma_alpha=np.inf, gamma_beta=np.inf, gamma_s=np.inf)}
    for w in TABLE3_UNBOUNDED:
        rows["J(%g,%g)" % w] = dict(are=F.are(model, ALPHA0, BETA0, "I", [w]),
                                    gamma_alpha=np.inf, gamma_beta=np.inf, gamma_s=np.inf)
    for w in TABLE3_BOUNDED:
        ga, gb, gs, _ = F.gross_error_sensitivities(model, ALPHA0, BETA0, "I", [w])
        rows["J(%g,%g)" % w] = dict(are=F.are(model, ALPHA0, BETA0, "I", [w]),
                                    gamma_alpha=ga, gamma_beta=gb, gamma_s=gs)
    return rows


# ---------------------------------------------------------------------------
# Corollary 1
# ---------------------------------------------------------------------------

def _Y_at(model, p, beta):
    return float(F._Y_from_tail(model, beta, np.array([1.0 - p]))[0])


def corollary1(model, ps=(0.99, 0.995), h=1e-6):
    """First entry of g^T I^{-1}, g = (-Y_beta(p)/alpha^2, dY_beta(p)/dbeta / alpha).

    A nonzero value implies that the influence function of log VaR_p of the
    MLE is unbounded, since |S_alpha(x)| -> infinity while S_beta(x) stays
    bounded as x -> infinity.
    """
    I_inv = np.linalg.inv(F.fisher_information(model, ALPHA0, BETA0)[0])
    out = {}
    for p in ps:
        g = np.array([-_Y_at(model, p, BETA0) / ALPHA0 ** 2,
                      (_Y_at(model, p, BETA0 + h) - _Y_at(model, p, BETA0 - h))
                      / (2 * h) / ALPHA0])
        out[str(p)] = float((g @ I_inv)[0])
    return out


# ---------------------------------------------------------------------------
# Section 4.4: Condition (S), kappa and rho
# ---------------------------------------------------------------------------

def condition_S(model, betas=None, step=10):
    """Largest decrease of log Y_{beta'}(u) - log Y_beta(u) between neighboring
    u values, over consecutive beta < beta' on a grid with spacing 0.01 over
    [-10, 3.5] and 1e-5 <= u <= 1 - 1e-15 (every 10th grid point).  Values of
    the order of 1e-10 are floating-point rounding error."""
    if betas is None:
        betas = np.round(np.arange(-10, 3.5001, 0.01), 4)
        betas = betas[np.abs(betas) > 1e-9]
    mask = (F.Z > -11.5) & (F.Z < 34.5) & (np.arange(len(F.Z)) % step == 0)
    prev, worst = None, 0.0
    for b in betas:
        ly = np.log(F.Y_beta(model, b)[mask])
        if prev is not None:
            worst = max(worst, -np.min(np.diff(ly - prev)))
        prev = ly
    return float(worst)


def condition_S_beyond(model, starts=(3.8, 4.0, 5.0), d=0.05):
    """Largest decrease of the log-ratio for beta > 3.5 (Condition (S) fails)."""
    return {str(b): condition_S(model, betas=np.array([b, b + d])) for b in starts}


KAPPA_WEIGHTS = ([(a, b) for a in ARE.TABLE1_A for b in ARE.TABLE1_B]
                 + [(1.3, 1.6), (1.25, 2), (1, 2), (0.8, 2), (5, 5), (1.35, 3.5),
                    (1.15, 4), (4, 12), (1.25, 9), (2, 0.8), (1, 1)])


def kappa_minimum(model, weights=KAPPA_WEIGHTS):
    """For each weight in Tables 1-3: beta_min(J) = argmin kappa(beta) and
    whether kappa is strictly decreasing on [-12, beta_min(J)]."""
    betas = np.concatenate([np.linspace(-12, -0.02, 120), np.linspace(0.02, 12, 240)])
    Ys = [F.Y_beta(model, b) for b in betas]
    out = {}
    for w in weights:
        J = F.kumaraswamy_J(*w)

        def kappa_of(y):
            m1 = F.trap(J * y * F.DU)
            return m1 / np.sqrt(F.trap(J * y * y * F.DU) - m1 ** 2)

        k = np.array([kappa_of(y) for y in Ys])
        i = int(np.argmin(k))
        r = minimize_scalar(lambda be: kappa_of(F.Y_beta(model, be)),
                            bounds=(betas[max(i - 1, 0)], betas[min(i + 1, len(betas) - 1)]),
                            method="bounded", options={"xatol": 1e-4})
        out["J(%g,%g)" % w] = dict(beta_min=float(r.x),
                                   decreasing_to_min=bool(np.all(np.diff(k[: i + 1]) < 0)))
    vals = [v["beta_min"] for v in out.values()]
    return dict(weights=out, range=[min(vals), max(vals)],
                all_decreasing=all(v["decreasing_to_min"] for v in out.values()))


def rho_derivative(model="ll", a_values=(3.5, 3.6, 3.7, 3.8, 3.9), b=2.0, h=1e-4):
    """rho'(beta) at beta = 0.5 for J_1 = J(1, 1) and J_2 = J(a, 2)."""
    J1 = F.kumaraswamy_J(1, 1)
    out = {}
    for a in a_values:
        J2 = F.kumaraswamy_J(a, b)
        rho = lambda be: F.rho_pop(model, be, J1, J2)
        out[str(a)] = float((rho(BETA0 + h) - rho(BETA0 - h)) / (2 * h))
    return out


def main():
    out = {"table3": {}, "corollary1": {}, "condition_S": {}, "condition_S_beyond": {},
           "kappa_minimum": {}, "rho_derivative": rho_derivative()}
    for model in F.MODELS:
        out["table3"][model] = table3(model)
        out["corollary1"][model] = corollary1(model)
        out["condition_S"][model] = condition_S(model)
        out["condition_S_beyond"][model] = condition_S_beyond(model)
        out["kappa_minimum"][model] = kappa_minimum(model)
        print(F.MODEL_NAMES[model], "done", flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", "robustness.json")
    json.dump(out, open(path, "w"), indent=1)   # infinity is written as Infinity
    print("wrote", path)


if __name__ == "__main__":
    main()
