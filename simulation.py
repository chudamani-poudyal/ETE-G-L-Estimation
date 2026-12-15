"""
simulation.py
=============

Monte Carlo studies of the paper.

    python simulation.py clean          # Table 4  (Section 5.1)
    python simulation.py contamination  # Table 5  (Section 5.2)
    python simulation.py small_b        # Tables 8-9 (Appendix B.7 / Supplement S2)
    python simulation.py all

Each study writes a JSON file to ``results/``; ``tables_figures.py`` turns
these files into the LaTeX tables.  All random numbers come from
``numpy.random.default_rng`` with the fixed seeds below, so the results in
``results/`` are reproduced exactly.

Add ``--quick`` to run a reduced number of replications for a fast check
(the output then goes to ``results/quick/`` and does not overwrite the
files used in the paper).

Approximate run times on a 2-core machine: clean about 1 hour (the MLE
dominates), contamination about 15 minutes, small_b about 30 minutes.
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize, minimize_scalar

import functions as F

HERE = os.path.dirname(os.path.abspath(__file__))

# True parameters of all simulation studies.
ALPHA0, BETA0, THETA0 = 2.0, 0.5, 1.0


def _out_dir(quick):
    d = os.path.join(HERE, "results", "quick" if quick else "")
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Table 4: uncontaminated samples, Strategy I and MLE
# ---------------------------------------------------------------------------

CLEAN_N = [100, 250, 500, 1000]
CLEAN_REPS = 10_000
CLEAN_WEIGHTS = [(1, 1), (0.3, 1), (0.8, 1), (1.2, 1.3), (2, 1), (5, 5), (4, 12)]


def _clean_seed(n, model):
    return 1000 * n + (1 if model == "ll" else 2)


def _mle_clean(args):
    """MLE for one sample: Nelder-Mead from the true value and from the
    J(1, 1) L-estimate.  Also returns the MLE restricted to
    beta in [-15, 3.5]: if the unrestricted maximizer lies outside, beta is
    set to the nearer end and alpha is re-maximized (Table 4)."""
    model, x, start2 = args
    best = None
    for a0, b0 in [(ALPHA0, BETA0), start2]:
        r = minimize(F._negloglik, [np.log(a0), b0], args=(x, THETA0, model),
                     method="Nelder-Mead",
                     options=dict(xatol=1e-9, fatol=1e-10, maxiter=20000))
        if best is None or r.fun < best.fun:
            best = r
    a, b = float(np.exp(best.x[0])), float(best.x[1])
    ac, bc = a, b
    if b > F.BETA_HIGH or b < F.BETA_LOW:
        bc = min(max(b, F.BETA_LOW), F.BETA_HIGH)
        r1 = minimize_scalar(lambda la: F._negloglik([la, bc], x, THETA0, model),
                             bounds=(-6, 6), method="bounded",
                             options=dict(xatol=1e-10))
        ac = float(np.exp(r1.x))
    return a, b, ac, bc


def _summary(a, b, flag, n, I_inv):
    """Standardized means, RE (Eq. (30)) and proportion of flagged samples."""
    E = np.vstack([a - ALPHA0, b - BETA0])
    mse = E @ E.T / len(a)
    re = np.sqrt(np.linalg.det(I_inv / n) / np.linalg.det(mse))
    return dict(mean_alpha_ratio=float(np.mean(a) / ALPHA0),
                mean_beta_ratio=float(np.mean(b) / BETA0),
                re=float(re), no_root=float(np.mean(flag)))


def run_clean(reps=CLEAN_REPS, quick=False):
    out = {}
    for model in F.MODELS:
        I_inv = np.linalg.inv(F.fisher_information(model, ALPHA0, BETA0)[0])
        tables = {w: F.Strategy1Table(model, *w) for w in CLEAN_WEIGHTS}
        out[model] = {}
        for n in CLEAN_N:
            rng = np.random.default_rng(_clean_seed(n, model))
            X = np.sort(F.rvs(model, (reps, n), ALPHA0, BETA0, THETA0, rng), axis=1)
            res = {}
            for w in CLEAN_WEIGHTS:
                res[f"J{w}"] = tables[w].fit(X, THETA0)
            a11, b11, _ = res["J(1, 1)"]
            with Pool() as pool:
                mm = np.array(pool.map(_mle_clean,
                                       [(model, X[r], (a11[r], b11[r])) for r in range(reps)],
                                       chunksize=50))
            res["MLE_unrestricted"] = (mm[:, 0], mm[:, 1], np.zeros(reps, bool))
            res["MLE"] = (mm[:, 2], mm[:, 3],
                          (mm[:, 1] > F.BETA_HIGH) | (mm[:, 1] < F.BETA_LOW))
            out[model][str(n)] = {k: _summary(a, b, fl, n, I_inv) for k, (a, b, fl) in res.items()}
            print(model, n, "done", flush=True)
    path = os.path.join(_out_dir(quick), "table4_clean.json")
    json.dump(dict(settings=dict(alpha=ALPHA0, beta=BETA0, theta=THETA0, reps=reps,
                                 seeds="1000*n + (1 for ETELL, 2 for ETELN)"),
                   results=out), open(path, "w"), indent=1)
    print("wrote", path)


# ---------------------------------------------------------------------------
# Table 5: contamination study (ETELL only)
# ---------------------------------------------------------------------------

CONTAM_SEED = 20261211
CONTAM_N, CONTAM_REPS = 100, 1000
CONTAM_ALPHA = 0.5                  # contaminating ETELL(0.5, 0.5, 1)
CONTAM_EPS = [0.0, 0.02, 0.05]
CONTAM_WEIGHTS = [(1, 1), (1, 1.3), (1.3, 1.6), (1, 2), (1.25, 2), (5, 5),
                  (1.25, 9), (2, 0.8), (1.15, 4), (1.35, 3.5)]


def _contam_sample(rng, eps, reps):
    """reps samples of size 100; the first round(eps n) observations of each
    sample come from the contaminating distribution."""
    X = F.quantile("ll", rng.uniform(size=(reps, CONTAM_N)), ALPHA0, BETA0, THETA0)
    m = int(round(eps * CONTAM_N))
    if m > 0:
        X[:, :m] = F.quantile("ll", rng.uniform(size=(reps, m)), CONTAM_ALPHA, BETA0, THETA0)
    return np.sort(X, axis=1)


def _mle_contam(x):
    """Unrestricted MLE: Nelder-Mead from three starting values."""
    best = None
    for p0 in ([np.log(2.0), 0.5], [np.log(1.0), -1.0], [np.log(0.5), 3.0]):
        r = minimize(F._negloglik, p0, args=(x, THETA0, "ll"), method="Nelder-Mead",
                     options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    return float(np.exp(best.x[0])), float(best.x[1])


def _mle_contam_restricted(x):
    """MLE restricted to beta in [-15, 3.5] (L-BFGS-B, three starting values)."""
    best = None
    for p0 in ([np.log(2.0), 0.5], [np.log(1.0), -1.0], [np.log(0.5), 3.0]):
        r = minimize(F._negloglik, p0, args=(x, THETA0, "ll"), method="L-BFGS-B",
                     bounds=[(np.log(1e-3), np.log(1e3)), (F.BETA_LOW, F.BETA_HIGH)])
        if best is None or r.fun < best.fun:
            best = r
    return float(np.exp(best.x[0])), float(best.x[1])


def run_contamination(reps=CONTAM_REPS, quick=False):
    rng = np.random.default_rng(CONTAM_SEED)
    tables = {w: F.Strategy1Table("ll", *w) for w in CONTAM_WEIGHTS}
    true_var = F.value_at_risk("ll", 0.99, ALPHA0, BETA0, THETA0)
    out = {}
    for eps in CONTAM_EPS:
        X = _contam_sample(rng, eps, reps)
        res = {}
        for w in CONTAM_WEIGHTS:
            a, b, nr = tables[w].fit(X, THETA0)
            res["J(%g,%g)" % w] = dict(alpha=a.tolist(), beta=b.tolist(),
                                       no_root=float(nr.mean()))
        with Pool() as pool:
            mu = np.array(pool.map(_mle_contam, list(X)))
            mr = np.array(pool.map(_mle_contam_restricted, list(X)))
        res["MLE_unrestricted"] = dict(alpha=mu[:, 0].tolist(), beta=mu[:, 1].tolist())
        res["MLE"] = dict(alpha=mr[:, 0].tolist(), beta=mr[:, 1].tolist())
        out[str(eps)] = res
        print("eps", eps, "done", flush=True)
    path = os.path.join(_out_dir(quick), "table5_contamination.json")
    json.dump(dict(settings=dict(alpha=ALPHA0, beta=BETA0, theta=THETA0,
                                 contaminating_alpha=CONTAM_ALPHA, n=CONTAM_N,
                                 reps=reps, seed=CONTAM_SEED, true_var99=true_var),
                   results=out), open(path, "w"))
    print("wrote", path)


# ---------------------------------------------------------------------------
# Tables 8-9: weights with b <= 1/2 (Proposition 2)
# ---------------------------------------------------------------------------

SMALLB_N = [100, 1_000, 10_000, 100_000]
TABLE8_SEED, TABLE8_REPS = 2026, 2000
TABLE8_WEIGHTS = [(1, 0.3), (1, 0.45), (1, 0.8), (1, 1.3)]
TABLE9_SEED, TABLE9_REPS = 2027, 4000
TABLE9_B = [0.5, 0.8]


def _sorted_samples(rng, model, reps, n, chunk_size=2e7):
    """Yield sorted samples in chunks of at most chunk_size values."""
    chunk = max(1, int(chunk_size // n))
    for s in range(0, reps, chunk):
        r = min(chunk, reps - s)
        yield np.sort(F.rvs(model, (r, n), ALPHA0, BETA0, THETA0, rng), axis=1)


def run_small_b(quick=False):
    """Table 8: finite-sample RE of Strategy I (ETELL) for J(1, b).
    Table 9: n Var(mu_hat_1), h_1 = log(x / theta), weights J(1, b)."""
    r8 = 200 if quick else TABLE8_REPS
    r9 = 400 if quick else TABLE9_REPS
    ns = SMALLB_N[:2] if quick else SMALLB_N

    # Table 8
    rng = np.random.default_rng(TABLE8_SEED)
    det_I_inv = 1.0 / np.linalg.det(F.fisher_information("ll", ALPHA0, BETA0)[0])
    t8 = {}
    for w in TABLE8_WEIGHTS:
        tab = F.Strategy1Table("ll", *w)
        row = {}
        for n in ns:
            A, B = [], []
            for X in _sorted_samples(rng, "ll", r8, n):
                a, b, _ = tab.fit(X, THETA0)
                A.append(a)
                B.append(b)
            E = np.vstack([np.concatenate(A) - ALPHA0, np.concatenate(B) - BETA0])
            mse = E @ E.T / r8
            row[str(n)] = float(np.sqrt(det_I_inv / n ** 2 / np.linalg.det(mse)))
        are_w = F.are("ll", ALPHA0, BETA0, "I", [w]) if w[1] > 0.5 else 0.0
        t8["J(%g,%g)" % w] = dict(re=row, are=are_w)
        print("Table 8", w, row, flush=True)

    # Table 9
    rng = np.random.default_rng(TABLE9_SEED)
    t9 = {}
    for model in F.MODELS:
        for b in TABLE9_B:
            row = {}
            for n in ns:
                w = F.kumaraswamy_weights(n, 1, b)
                vals = np.concatenate([np.log(X / THETA0) @ w
                                       for X in _sorted_samples(rng, model, r9, n)])
                row[str(n)] = float(n * np.var(vals, ddof=1))
            t9[f"{model}_b{b}"] = row
            print("Table 9", model, b, row, flush=True)

    path = os.path.join(_out_dir(quick), "tables8_9_small_b.json")
    json.dump(dict(settings=dict(alpha=ALPHA0, beta=BETA0, theta=THETA0,
                                 table8=dict(seed=TABLE8_SEED, reps=r8),
                                 table9=dict(seed=TABLE9_SEED, reps=r9)),
                   table8=t8, table9=t9), open(path, "w"), indent=1)
    print("wrote", path)


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("study", choices=["clean", "contamination", "small_b", "all"])
    p.add_argument("--quick", action="store_true",
                   help="reduced replications; output in results/quick/")
    args = p.parse_args()
    if args.study in ("clean", "all"):
        run_clean(reps=200 if args.quick else CLEAN_REPS, quick=args.quick)
    if args.study in ("contamination", "all"):
        run_contamination(reps=100 if args.quick else CONTAM_REPS, quick=args.quick)
    if args.study in ("small_b", "all"):
        run_small_b(quick=args.quick)


if __name__ == "__main__":
    main()
