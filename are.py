"""
are.py
======

Asymptotic relative efficiency of the L-estimators relative to the MLE
(Section 3.6, Eq. (20)), at (alpha, beta) = (2, 0.5).

    python are.py

Writes ``results/are.json`` with

* Table 1: Strategy I (common weight J(a, b), h_1 = log, h_2 = log^2);
* Table 2: Strategy II (h = log, J_1 = J(1, 1), J_2 = J(a, b));
* the ARE values quoted in the text of Section 3.6.

By Theorem 2 the asymptotic covariance is infinite when b <= 1/2, and the
ARE is then reported as 0.  The ARE does not depend on alpha or theta.
Run time: about 2 minutes.
"""

from __future__ import annotations

import json
import os

import functions as F

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA0, BETA0 = 2.0, 0.5

TABLE1_A = [0.5, 0.8, 1.0, 1.2, 2.0, 5.0]
TABLE1_B = [0.8, 1.0, 1.3, 2.0, 5.0, 9.0]          # plus the column b <= 0.5 (ARE 0)
TABLE2_A = [0.5, 0.8, 1.2, 2.0, 4.0, 5.0]
TABLE2_B = [0.8, 1.0, 2.0, 7.0, 12.0]

# Values quoted in the text (Section 3.6).
TEXT_STRATEGY1 = [(1.25, 9.0), (0.8, 2.0), (2.0, 0.8)]
TEXT_STRATEGY2 = [((1, 1.3), (2, 1.3)), ((1, 1.3), (3, 1.3))]


def strategy1(model, a, b):
    return 0.0 if b <= 0.5 else F.are(model, ALPHA0, BETA0, "I", [(a, b)])


def strategy2(model, w1, w2):
    return F.are(model, ALPHA0, BETA0, "II", [w1, w2])


def main():
    out = {"table1": {}, "table2": {}, "text": {}}
    for model in F.MODELS:
        out["table1"][model] = {str(a): {str(b): strategy1(model, a, b) for b in TABLE1_B}
                                for a in TABLE1_A}
        out["table2"][model] = {str(a): {str(b): strategy2(model, (1, 1), (a, b))
                                         for b in TABLE2_B}
                                for a in TABLE2_A}
        out["text"][model] = {
            "strategy1": {"J(%g,%g)" % w: strategy1(model, *w) for w in TEXT_STRATEGY1},
            "strategy2": {"J(%g,%g)&J(%g,%g)" % (*w1, *w2): strategy2(model, w1, w2)
                          for w1, w2 in TEXT_STRATEGY2},
        }
        print(F.MODEL_NAMES[model], "done", flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", "are.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
