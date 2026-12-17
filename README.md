# Flexible L-Estimation of the ETE-G Family of Distributions

Code and data for

Code and data for

> Amina Issoufou Anaroua and Chudamani Poudyal (2026).
> *Flexible L-Estimation of the Enriched Truncated Exponentiated Generalized
> Family of Distributions.* [arXiv:2612.25615](https://arxiv.org/abs/2612.25615).

Section, equation, table and figure numbers in this repository refer to
[arXiv:2612.25615](https://arxiv.org/abs/2612.25615).

The paper develops L-estimators with Kumaraswamy weight functions for the
ETELL (log-logistic baseline) and ETELN (lognormal baseline) members of the
ETE-G family of Dankwa and Cooray (2026), and studies their efficiency,
robustness and behavior on Norwegian fire insurance claims. This repository
reproduces every table, figure and numerical value reported in the paper and
its supplementary material.

## Requirements

Python 3.10 or later with NumPy (2.0 or later), SciPy, pandas and Matplotlib:

```bash
pip install -r requirements.txt
```

The exact versions used for the results are listed in `environment.txt`.

## Quick start

```bash
python run_all.py --quick     # whole pipeline with few replications (~7 min)
python run_all.py --tables    # rebuild all tables and figures from results/ (~1 min)
python run_all.py             # full reproduction (~2.5 hours on 2 cores)
```

The quick run writes simulation and bootstrap output to `results/quick/` and
does not change the files used in the paper.

## Repository structure

```
ETE-G-L-Estimation/
│
├── README.md
├── LICENSE
├── requirements.txt                  # Python packages
├── environment.txt                   # versions used for the results
│
├── functions.py                      # Core library: distributions, weights, estimators,
│                                     #   ARE, influence functions, VaR/CTE, KS/CvM
├── are.py                            # Tables 1-2: asymptotic relative efficiency
├── robustness.py                     # Table 3, Corollary 1, Section 4.4 checks
├── simulation.py                     # Tables 4, 5, 8, 9: simulation studies
├── real_data_analysis.py             # Section 6, Tables 6-7: Norwegian fire claims
├── tables_figures.py                 # LaTeX tables and Figures 1-2
├── run_all.py                        # Runs everything in order
│
├── data/
│   ├── README.md                     # Source, citation, subsample construction
│   ├── norwegianfire.csv             # 9,181 claims, 1972-1992 (kNOK)
│   └── subsample_n50.csv             # 50-claim subsample of Section 6.2
│
├── results/                          # Saved outputs used in the paper
│   ├── are.json
│   ├── robustness.json
│   ├── table4_clean.json
│   ├── table5_contamination.json
│   ├── tables8_9_small_b.json
│   ├── real_data.json
│   └── latex/                        # LaTeX rows of Tables 1-9
│       ├── table1.tex
│       └── ...  table9.tex
│
└── figures/
    ├── IF_ETELL.pdf                  # Figure 1
    └── QQ_ETELL_n50.pdf              # Figure 2
```
## Where each result comes from

| Paper | Script | Output | Run time* |
|---|---|---|---|
| Table 1, Table 2, ARE values in Section 3.6 | `are.py` | `results/are.json` | 2 min |
| Table 3, Corollary 1, Section 4.4 checks | `robustness.py` | `results/robustness.json` | 15 min |
| Figure 1 | `tables_figures.py` | `figures/IF_ETELL.pdf` | 1 min |
| Table 4 | `simulation.py clean` | `results/table4_clean.json` | 60 min |
| Table 5 | `simulation.py contamination` | `results/table5_contamination.json` | 15 min |
| Section 6.1 | `real_data_analysis.py` | `results/real_data.json` | 20 min |
| Tables 6–7, Figure 2, Section 6.2–6.3 text, Corollary 2 values | `real_data_analysis.py`, `tables_figures.py` | `results/real_data.json`, `figures/QQ_ETELL_n50.pdf` | (included above) |
| Tables 8–9 (Appendix B.7 / Supplement S2) | `simulation.py small_b` | `results/tables8_9_small_b.json` | 30 min |

\*On a 2-core 2.1 GHz machine.

## Implementation notes

* **Integration grid.** Integrals over u ∈ (0, 1) use the trapezoidal rule on
  u = 1/(1 + e^{−z}), z ∈ [−45, 45], with 180,001 points, which resolves
  1 − u down to about 10⁻¹⁹ (Appendix B). Weights with 1/2 < b < 1 require
  this resolution; truncated grids overstate the ARE.
* **Search interval.** Strategy I and II solve their estimating equations for
  β ∈ [−15, 3.5] (Section 4.4). If there is no root, Strategy I reports the
  minimizer of |κ(β) − κ̂| and flags the fit (`root_found = False`; † in
  Table 6).
* **Simulations.** Strategy I fits in the simulations use
  `functions.Strategy1Table`, which tabulates κ(β) once and inverts it by
  interpolation; κ is strictly decreasing on [−15, 3.5]. The MLE in Tables 4
  and 5 is restricted to the same interval for comparability; the
  unrestricted MLE is also saved.
* **Goodness of fit.** The p-values in Section 6.1 come from a parametric
  bootstrap in which the parameters are re-estimated on every bootstrap
  sample.
* **Seeds.** Table 4: `1000·n + 1` (ETELL) and `1000·n + 2` (ETELN);
  Table 5: `20261211`; Table 8: `2026`; Table 9: `2027`; subsample: `123`;
  bootstrap: `2028`. All use `numpy.random.default_rng`.

## Example

```python
import numpy as np
import functions as F

x = np.loadtxt("data/subsample_n50.csv", skiprows=1)     # 50 claims, kNOK
theta = 500.0

fit = F.fit_strategy1(x, theta, "ll", a=1.3, b=1.6)      # Strategy I, J(1.3, 1.6)
print(fit)                                               # alpha 1.60, beta -0.71

print(F.value_at_risk("ll", 0.99, fit.alpha, fit.beta, theta))   # VaR_0.99
print(F.cte("ll", 0.99, fit.alpha, fit.beta, theta))             # CTE_0.99
print(F.are("ll", 2.0, 0.5, "I", [(1.3, 1.6)]))                  # ARE 0.974
```

## Citation

If you use this code, please cite the paper above. The ETE-G family is due to

> Dankwa, R. and Cooray, K. (2026). Enriched truncated exponentiated generalized
> family of distributions with application to heavy-tailed data.
> *ASTIN Bulletin* 56(2), 588–610. doi:10.1017/asb.2025.10081

and the data to the R package ReIns (see `data/README.md`).

## License

MIT (see `LICENSE`). The data are subject to the terms of the ReIns package.
