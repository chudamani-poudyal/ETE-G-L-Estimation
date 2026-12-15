"""
tables_figures.py
=================

Builds the LaTeX bodies of Tables 1-9 from the JSON files in ``results/``
and draws Figures 1-2.

    python tables_figures.py

Output
------
results/latex/table1.tex ... table9.tex   rows of each tabular environment,
                                          formatted as in the paper
figures/IF_ETELL.pdf                      Figure 1
figures/QQ_ETELL_n50.pdf                  Figure 2

Run ``are.py``, ``robustness.py``, ``simulation.py`` and
``real_data_analysis.py`` first (or use the files already in ``results/``).
"""

from __future__ import annotations

import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import functions as F  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
TEX = os.path.join(RES, "latex")
FIG = os.path.join(HERE, "figures")


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def load(name):
    with open(os.path.join(RES, name)) as fh:
        return json.load(fh)


def f3(v):
    """0.894 -> .894; 1.007 -> 1.007; 0 -> 0."""
    if v == 0:
        return "0"
    s = f"{v:.3f}"
    return s[1:] if s.startswith("0.") else s


def f2(v):
    s = f"{v:.2f}"
    return s.replace("-", "$-$")


def sig3(v):
    """Three significant digits with trailing zeros: 2.60, 9.66, 71.1;
    one decimal for values of 100 or more (163.9)."""
    if v == math.inf:
        return r"$\infty$"
    return f"{v:.2f}" if v < 10 else f"{v:.1f}"


def thousands(v):
    return r"$\infty$" if v == math.inf else f"{v:,.0f}"


def sci(v):
    """2.9e-14 -> 2.9 \\times 10^{-14}."""
    if v is None:
        return "--"
    e = int(math.floor(math.log10(v)))
    return rf"${v / 10 ** e:.1f} \times 10^{{{e}}}$"


def label(name):
    """'J(1.3,1.6)' -> '$J(1.3, 1.6)$'; 'J2(1,2)' -> '$J_{2}(1, 2)$'."""
    if name.startswith("MLE"):
        return "MLE"
    inner = name.split("(")[1].rstrip(")").replace(",", ", ").replace(",  ", ", ")
    return f"$J_{{2}}({inner})$" if name.startswith("J2") else f"$J({inner})$"


def write(name, rows):
    os.makedirs(TEX, exist_ok=True)
    path = os.path.join(TEX, name)
    with open(path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print("wrote", path)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def tables_1_2():
    d = load("are.json")
    rows = []
    for a in d["table1"]["ll"]:
        cells = [f"{float(a):.1f}"]
        for model in F.MODELS:
            cells += ["0"] + [f3(v) for v in d["table1"][model][a].values()]
        rows.append(" & ".join(cells) + r" \\")
    write("table1.tex", rows)
    rows = []
    for a in d["table2"]["ll"]:
        cells = [f"{float(a):.1f}"]
        for model in F.MODELS:
            cells += [f3(v) for v in d["table2"][model][a].values()]
        rows.append(" & ".join(cells) + r" \\")
    write("table2.tex", rows)


def table3():
    d = load("robustness.json")["table3"]
    rows = []
    for name in d["ll"]:
        cells = [label(name)]
        for model in F.MODELS:
            r = d[model][name]
            cells += [f3(r["are"]) if r["are"] != 1 else "1",
                      sig3(r["gamma_alpha"]), sig3(r["gamma_beta"]), sig3(r["gamma_s"])]
        rows.append(" & ".join(cells) + r" \\")
        if name == "J(2,0.8)":
            rows.append(r"\hline")
    write("table3.tex", rows)


def table4():
    d = load("table4_clean.json")["results"]
    order = ["MLE", "J(1, 1)", "J(0.3, 1)", "J(0.8, 1)", "J(1.2, 1.3)", "J(2, 1)",
             "J(5, 5)", "J(4, 12)"]
    rows = []
    for model in F.MODELS:
        rows += [r"\multicolumn{12}{c}{%s} \\" % F.MODEL_NAMES[model], r"\hline"]
        for k in order:
            r = {n: d[model][n][k] for n in ("100", "250", "500", "1000")}
            if k == "MLE":
                are_v = "1"
                lab = "MLE"
            else:
                w = tuple(float(v) for v in k[2:-1].split(","))
                # J(0.3, 1): with a < 1/2 the normalized estimator is not
                # root-n consistent (Proposition 1(c)), marked 0 with a dagger
                are_v = (r"0$^{\ddagger}$" if w[0] < 0.5
                         else f3(F.are(model, 2.0, 0.5, "I", [w])))
                lab = label("J(%g,%g)" % w)
            cells = ([lab, f2(r["100"]["mean_alpha_ratio"])]
                     + [f2(r[n]["mean_beta_ratio"]) for n in r]
                     + [f3(r[n]["re"]) for n in r]
                     + [f"{100 * r['100']['no_root']:.1f}", are_v])
            rows.append(" & ".join(cells) + r" \\")
        rows.append(r"\hline")
    write("table4.tex", rows)


def table5():
    d = load("table5_contamination.json")
    tv = d["settings"]["true_var99"]
    gs = load("robustness.json")["table3"]["ll"]
    order = ["MLE", "J(1,1)", "J(2,0.8)", "J(1,1.3)", "J(1.3,1.6)", "J(1.25,2)",
             "J(1,2)", "J(5,5)", "J(1.35,3.5)", "J(1.15,4)", "J(1.25,9)"]
    rows = []
    for k in order:
        cells = [r"MLE$^{\ast}$" if k == "MLE" else label(k), sig3(gs[k]["gamma_s"])]
        for eps in ("0.0", "0.02", "0.05"):
            a = np.array(d["results"][eps][k]["alpha"])
            b = np.array(d["results"][eps][k]["beta"])
            var = np.array([F.value_at_risk("ll", 0.99, ai, bi, 1.0) for ai, bi in zip(a, b)])
            cells += [f2(np.median(a) / 2.0), f2(np.median(var) / tv), f3(np.mean(a <= 1))]
        rows.append(" & ".join(cells) + r" \\")
        if k == "J(2,0.8)":
            rows.append(r"\hline")
    # unrestricted MLE, reported in the note to Table 5
    note = []
    for eps in ("0.0", "0.02", "0.05"):
        a = np.array(d["results"][eps]["MLE_unrestricted"]["alpha"])
        b = np.array(d["results"][eps]["MLE_unrestricted"]["beta"])
        br = np.array(d["results"][eps]["MLE"]["beta"])
        note.append(f"% eps={eps}: unrestricted MLE P1 = {f3(np.mean(a <= 1))}, "
                    f"median alpha/2 = {f2(np.median(a) / 2.0)}; "
                    f"restricted MLE at the bound beta = 3.5 in "
                    f"{100 * np.mean(br > F.BETA_HIGH - 1e-6):.1f}% of samples")
    write("table5.tex", rows + note)


def tables_6_7():
    d = load("real_data.json")
    t6 = d["table6"]
    rows = []
    for name in t6["sampled"]:
        r0, r1 = t6["sampled"][name], t6["modified"][name]
        dag = lambda r: r"$^{\dagger}$" if not r["root_found"] else ""
        cells = [label(name), sci(r0["w_n"])]
        for r in (r0, r1):
            cells += [f2(r["alpha"]), f2(r["beta"]) + dag(r), f3(r["D"]), f3(r["W"])]
        rows.append(" & ".join(cells) + r" \\")
    write("table6.tex", rows)
    t7 = d["table7"]
    rows = []
    for name in t7["sampled"]:
        cells = ["Empirical" if name == "Empirical" else label(name)]
        for lab in ("sampled", "modified"):
            for p in ("0.99", "0.995"):
                r = t7[lab][name][p]
                cells += [thousands(r["VaR"]), thousands(r["CTE"])]
        rows.append(" & ".join(cells) + r" \\")
    write("table7.tex", rows)


def tables_8_9():
    d = load("tables8_9_small_b.json")
    rows = []
    for k, r in d["table8"].items():
        cells = [label(k)] + [f"{v:.3f}" for v in r["re"].values()]
        cells.append("0" if r["are"] == 0 else f"{r['are']:.3f}")
        rows.append(" & ".join(cells) + r" \\")
    write("table8.tex", rows)
    rows = []
    for k, r in d["table9"].items():
        model, b = k.split("_b")
        rows.append(" & ".join([F.MODEL_NAMES[model], b] + [f"{v:.3f}" for v in r.values()])
                    + r" \\")
    write("table9.tex", rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

STYLE = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
         "axes.edgecolor": "#555", "axes.grid": True, "grid.color": "#e6e6e6",
         "grid.linewidth": 0.6}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
DASHES = ["--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1))]


def figure1():
    """Influence functions of alpha_hat and beta_hat, ETELL(2, 0.5, 1)."""
    a0, b0 = 2.0, 0.5
    IF_mle = F.mle_influence_functions("ll", a0, b0)
    logx = F.Y_beta("ll", b0) / a0                     # log(x / theta) on the grid
    sel = logx < 14
    weights = [(1, 1), (2, 0.8), (1, 1.3), (1, 2), (5, 5)]
    styles = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        for k, title in enumerate([r"$IF(x;\widehat{\alpha})$", r"$IF(x;\widehat{\beta})$"]):
            ax[k].plot(logx[sel], IF_mle[k][sel], color="k", lw=2, label="MLE")
            for i, w in enumerate(weights):
                IF = F.influence_functions("ll", a0, b0, "I", [w])
                ax[k].plot(logx[sel], IF[k][sel], color=COLORS[i], lw=2, ls=styles[i],
                           label=r"$J(%g,%g)$" % w)
            ax[k].set_xlabel(r"$\log(x/\theta)$")
            ax[k].set_title(title, fontsize=11)
            ax[k].axhline(0, color="#999", lw=0.8)
        ax[0].set_ylim(-85, 15)
        ax[1].set_ylim(-40, 190)
        ax[1].legend(frameon=False, fontsize=8.5, loc="center right",
                     bbox_to_anchor=(1.0, 0.45), ncol=2)
        fig.tight_layout()
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(os.path.join(FIG, "IF_ETELL.pdf"))
        plt.close(fig)
    print("wrote figures/IF_ETELL.pdf")


def figure2():
    """QQ plots of the ETELL fits, subsample and modified subsample."""
    d = load("real_data.json")
    theta = d["theta"]
    s = np.array(d["subsample"])
    sm = s.copy()
    sm[-1] = 2_000_000.0
    names = ["MLE", "J(1.3,1.6)", "J(1,2)", "J(1.15,4)", "J(1.25,9)"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
        for k, (lab, data) in enumerate([("sampled", s), ("modified", sm)]):
            xs = np.sort(data)
            pp = (np.arange(1, len(xs) + 1) - 0.5) / len(xs)
            lo, hi = np.log(xs[0]) - 0.1, np.log(xs[-1]) + 0.3
            ax[k].plot([lo, hi], [lo, hi], color="#999", lw=1)
            for i, name in enumerate(names):
                r = d["table6"][lab][name]
                q = np.log(F.quantile("ll", pp, r["alpha"], r["beta"], theta))
                ax[k].plot(q, np.log(xs), lw=1.8, marker="o", ms=2.5,
                           color="k" if i == 0 else COLORS[i - 1],
                           ls="-" if i == 0 else DASHES[i - 1],
                           label="MLE" if i == 0 else r"$J(%s)$" % name[2:-1].replace(",", ", "))
            ax[k].set_xlabel("log of fitted ETELL quantile")
            ax[k].set_ylabel("log of observed claim")
            ax[k].set_title(["Sampled data ($n=50$)", "Modified sampled data"][k], fontsize=11)
        ax[0].legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(os.path.join(FIG, "QQ_ETELL_n50.pdf"))
        plt.close(fig)
    print("wrote figures/QQ_ETELL_n50.pdf")


def main():
    steps = [("are.json", tables_1_2), ("robustness.json", table3),
             ("table4_clean.json", table4), ("table5_contamination.json", table5),
             ("real_data.json", tables_6_7), ("tables8_9_small_b.json", tables_8_9),
             (None, figure1), ("real_data.json", figure2)]
    for needed, fn in steps:
        if needed and not os.path.exists(os.path.join(RES, needed)):
            print(f"skipped {fn.__name__}: results/{needed} not found")
            continue
        fn()


if __name__ == "__main__":
    main()
