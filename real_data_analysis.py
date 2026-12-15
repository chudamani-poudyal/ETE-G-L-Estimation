"""
real_data_analysis.py
=====================

Analysis of the Norwegian fire insurance claims (Section 6).

    python real_data_analysis.py              # full analysis
    python real_data_analysis.py --quick      # 20 bootstrap replications,
                                              # output in results/quick/

Data: ``data/norwegianfire.csv`` (claim sizes in thousands of NOK, 1972-1992;
see ``data/README.md``).  With theta = 500 kNOK the 9,020 claims above the
threshold are used (Section 6.1).

Writes ``results/real_data.json`` with

* Section 6.1: summary statistics; ETELL MLE and Strategy I J(1.3, 1.6)
  fits on the full sample and with the largest claim replaced by
  2,000,000 kNOK; VaR_0.99; KS and CvM statistics for ETELL and ETELN;
  parametric bootstrap p-values with re-estimated parameters; the weight
  on the largest claim; the number of claims recorded at round values;
* Section 6.2: the 50-claim subsample, Table 6 (ETELL fits), the ETELN fits
  quoted in the text;
* Section 6.3: Table 7 (VaR and CTE);
* Section 4.3: the values of L_y needed to increase Delta_hat by 10%
  (Corollary 2 and Eq. (29)).

Run time: about 20 minutes with the default 500 bootstrap replications.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

import functions as F

HERE = os.path.dirname(os.path.abspath(__file__))
THETA = 500.0                     # threshold in kNOK (Dankwa et al., 2026)
EXTREME = 2_000_000.0             # artificial value of the modified largest claim
SUBSAMPLE_SEED, SUBSAMPLE_N = 123, 50
BOOT_SEED, BOOT_REPS = 2028, 500

STRATEGY1 = [(1, 1), (1, 1.3), (1.3, 1.6), (1.25, 2), (1, 2), (5, 5),
             (1.35, 3.5), (1.15, 4), (1.25, 9)]
STRATEGY2 = [(1, 2), (2, 1), (1.8, 1.1), (2.2, 1.1)]       # J_1 = J(1, 1)
TABLE7 = ["MLE", "J(1,1.3)", "J(1.3,1.6)", "J(1.25,2)", "J(1,2)", "J(5,5)",
          "J(1.15,4)", "J(1.25,9)", "J2(1.8,1.1)"]
ETELN_TEXT = [(1.15, 4), (1.25, 9), (1, 2), (1.3, 1.6)]
COROLLARY2 = [(1, 1), (1.3, 1.6), (1, 2), (1.25, 9)]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_claims():
    """Sorted claims above theta (9,020 values, kNOK)."""
    d = pd.read_csv(os.path.join(HERE, "data", "norwegianfire.csv"))
    x = d["size"].to_numpy(float)
    return np.sort(x[x > THETA])


def draw_subsample(x_sorted):
    """The 50-claim subsample of Section 6.2: drawn without replacement from
    the sorted claims with numpy.random.default_rng(123).choice."""
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    idx = rng.choice(x_sorted.shape[0], size=SUBSAMPLE_N, replace=False)
    return np.sort(x_sorted[idx])


def modify_largest(x):
    """Replace the largest claim by 2,000,000 kNOK."""
    y = np.sort(np.asarray(x, float)).copy()
    y[-1] = EXTREME
    return y


def skewness(x):
    """Adjusted Fisher-Pearson sample skewness."""
    n = len(x)
    m = x.mean()
    g1 = np.mean((x - m) ** 3) / np.mean((x - m) ** 2) ** 1.5
    return float(np.sqrt(n * (n - 1)) / (n - 2) * g1)


# ---------------------------------------------------------------------------
# Section 6.1: full sample
# ---------------------------------------------------------------------------

_BOOT = {}


def _boot_init(model, kind, alpha, beta, n, table):
    _BOOT.update(model=model, kind=kind, alpha=alpha, beta=beta, n=n, table=table)


def _boot_one(seed):
    """One parametric bootstrap replication with re-estimated parameters."""
    g = _BOOT
    rng = np.random.default_rng(seed)
    y = np.sort(F.rvs(g["model"], g["n"], g["alpha"], g["beta"], THETA, rng))
    if g["kind"] == "MLE":
        r = minimize(F._negloglik, [np.log(g["alpha"]), g["beta"]],
                     args=(y, THETA, g["model"]), method="Nelder-Mead",
                     options=dict(xatol=1e-7, fatol=1e-8))
        a, b = float(np.exp(r.x[0])), float(r.x[1])
    else:
        a, b, _ = g["table"].fit(y[None, :], THETA)
        a, b = float(a[0]), float(b[0])
    return F.gof_statistics(y, g["model"], a, b, THETA)


def bootstrap_pvalues(x, model, kind, fit, reps, table=None):
    """Parametric bootstrap p-values of D_n and W_n with re-estimated
    parameters: samples are drawn from the fitted model and the estimator
    is applied again to each sample.  Strategy I refits use the tabulated
    fitter of functions.Strategy1Table."""
    D0, W0 = F.gof_statistics(x, model, fit.alpha, fit.beta, THETA)
    seeds = np.random.SeedSequence(BOOT_SEED).generate_state(reps)
    with Pool(initializer=_boot_init,
              initargs=(model, kind, fit.alpha, fit.beta, len(x), table)) as pool:
        sims = np.array(pool.map(_boot_one, seeds.tolist()))
    # p-value with the usual +1 correction: (1 + #{T* >= T}) / (reps + 1)
    p = lambda t, col: float((1 + np.sum(sims[:, col] >= t)) / (reps + 1))
    return dict(D=D0, W=W0, p_KS=p(D0, 0), p_CvM=p(W0, 1), reps=reps,
                null_quantiles_D=np.quantile(sims[:, 0], [0.5, 0.95, 0.99]).tolist(),
                null_quantiles_W=np.quantile(sims[:, 1], [0.5, 0.95, 0.99]).tolist())


def full_sample(x, boot_reps):
    xm = modify_largest(x)
    out = dict(n=len(x), min=float(x.min()), max=float(x.max()), mean=float(x.mean()),
               skewness=skewness(x),
               round_value_counts={str(int(k)): v for k, v in Counter(x).most_common(5)})
    fits = {}
    for model in F.MODELS:
        for name, fitter in [("MLE", lambda d: F.fit_mle(d, THETA, model)),
                             ("J(1.3,1.6)", lambda d: F.fit_strategy1(d, THETA, model, 1.3, 1.6))]:
            f, fm = fitter(x), fitter(xm)
            D, W = F.gof_statistics(x, model, f.alpha, f.beta, THETA)
            fits[f"{model}_{name}"] = dict(
                alpha=f.alpha, beta=f.beta, alpha_modified=fm.alpha, beta_modified=fm.beta,
                VaR99=F.value_at_risk(model, 0.99, f.alpha, f.beta, THETA),
                VaR99_modified=F.value_at_risk(model, 0.99, fm.alpha, fm.beta, THETA),
                D=D, W=W)
            if model == "ll" and boot_reps > 0:
                table = F.Strategy1Table("ll", 1.3, 1.6) if name != "MLE" else None
                fits[f"{model}_{name}"]["bootstrap"] = bootstrap_pvalues(
                    x, model, "MLE" if name == "MLE" else "L", f, boot_reps, table)
            print("full sample", model, name, "done", flush=True)
    out["fits"] = fits
    out["weight_on_largest"] = {"J(%g,%g)" % w: float(F.kumaraswamy_weights(len(x), *w)[-1])
                                for w in [(1, 1), (1.3, 1.6)]}
    return out


# ---------------------------------------------------------------------------
# Sections 6.2-6.3: subsample, Tables 6 and 7
# ---------------------------------------------------------------------------

def fit_all(x, model):
    """All estimators of Table 6 for one data set."""
    fits = {"MLE": F.fit_mle(x, THETA, model)}
    for w in STRATEGY1:
        fits["J(%g,%g)" % w] = F.fit_strategy1(x, THETA, model, *w)
    for w in STRATEGY2:
        fits["J2(%g,%g)" % w] = F.fit_strategy2(x, THETA, model, (1, 1), w)
    return fits


def weight_on_largest(n, name):
    """Normalized weight w_n on the largest claim (Proposition 3); for
    Strategy II the weight of J_2 is reported (Table 6)."""
    if name == "MLE":
        return None
    w = tuple(float(v) for v in name.split("(")[1].rstrip(")").split(","))
    return float(F.kumaraswamy_weights(n, *w)[-1])


def empirical_risk(x, p):
    """Empirical VaR (sample quantile) and CTE (mean of the claims above it)."""
    q = float(np.quantile(x, p))
    return q, float(x[x > q].mean())


def subsample_analysis(x_full):
    s = draw_subsample(x_full)
    sm = modify_largest(s)
    n = len(s)
    table6, table7 = {}, {}
    for label, data in [("sampled", s), ("modified", sm)]:
        fits = fit_all(data, "ll")
        rows = {}
        for name, f in fits.items():
            D, W = F.gof_statistics(data, "ll", f.alpha, f.beta, THETA)
            rows[name] = dict(alpha=f.alpha, beta=f.beta, root_found=f.root_found,
                              D=D, W=W, w_n=weight_on_largest(n, name))
        table6[label] = rows
        risk = {}
        for p in (0.99, 0.995):
            v, c = empirical_risk(data, p)
            risk.setdefault("Empirical", {})[str(p)] = dict(VaR=v, CTE=c)
            for name in TABLE7[0:]:
                f = fits[name]
                risk.setdefault(name, {})[str(p)] = dict(
                    VaR=F.value_at_risk("ll", p, f.alpha, f.beta, THETA),
                    CTE=F.cte("ll", p, f.alpha, f.beta, THETA))
        table7[label] = risk
        print("subsample", label, "done", flush=True)

    eteln = {}
    for label, data in [("sampled", s), ("modified", sm)]:
        f = F.fit_mle(data, THETA, "ln")
        row = {"MLE": dict(alpha=f.alpha, beta=f.beta, root_found=True)}
        for w in ETELN_TEXT:
            f = F.fit_strategy1(data, THETA, "ln", *w)
            row["J(%g,%g)" % w] = dict(alpha=f.alpha, beta=f.beta, root_found=f.root_found)
        eteln[label] = row
    return dict(subsample=s.tolist(), table6=table6, table7=table7, eteln=eteln)


def corollary2(s):
    """L_y = log(y / theta) at which Delta_hat increases by 10% when the
    largest claim is replaced by y (exact, from Eq. (29)), together with the
    large-y approximation {delta Delta_hat / [w (1 - w)]}^{1/2}."""
    L = np.log(np.sort(s) / THETA)
    out = {}
    for w in COROLLARY2:
        v = F.kumaraswamy_weights(len(s), *w)
        m1 = v @ L
        delta = v @ (L * L) - m1 ** 2
        wn, L0 = v[-1], L[-1]
        delta_y = lambda Ly: (delta + wn * (Ly ** 2 - L0 ** 2)
                              - 2 * wn * m1 * (Ly - L0) - wn ** 2 * (Ly - L0) ** 2)
        Ly = brentq(lambda t: delta_y(t) - 1.1 * delta, L0, 1e9)
        out["J(%g,%g)" % w] = dict(w_n=float(wn), L_y=float(Ly),
                                   y=float(THETA * np.exp(Ly)) if Ly < 700 else None,
                                   approximation=float(np.sqrt(0.1 * delta / (wn * (1 - wn)))))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true",
                   help="20 bootstrap replications; output in results/quick/")
    args = p.parse_args()
    boot = 20 if args.quick else BOOT_REPS

    x = load_claims()
    out = dict(theta=THETA, full_sample=full_sample(x, boot))
    out.update(subsample_analysis(x))
    out["corollary2"] = corollary2(np.array(out["subsample"]))
    out_dir = os.path.join(HERE, "results", "quick" if args.quick else "")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "real_data.json")
    json.dump(out, open(path, "w"), indent=1)   # infinite CTEs are written as Infinity
    print("wrote", path)


if __name__ == "__main__":
    main()
