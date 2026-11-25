"""(A) Paper-1 reinforcement, step 4: numerical companion to the identifiability theorem.

Theorem (paper 1, @sec-ident). For a pole law in the class M = {Re mu in span{k^(2j)}_(j<=d), Im mu in
span{k^p}_(p in P)} and a set K of distinct positive excited wavenumbers with |K| >= max(d + 1, |P|):
(a) a law in M is determined on all k >= 0 by its values on K (a Haar system on (0, inf));
(b) for any fitted law in M and e = mu_hat - lambda (lambda in M),
      |Re e(k)| <= C_re(k; K) max_K |Re e|,   |Im e(k)| <= C_im(k; K) max_K |Im e|,
      ||e||_K' <= gamma(K, K') ||e||_K,      gamma^2 = max(lambda_max(G_re', G_re), lambda_max(G_im', G_im)),
    with G = A^T A the Gram matrices of the basis on K and K'. The constants depend only on the basis and the
    wavenumber sets, not on the data or the fitting method, and they are attained.

This script (no training) computes:
1. C(k) by linear programming and gamma by a generalized eigenvalue, for the classes used in the paper;
2. a check of (b) on a19 (training forced at k <= 8, pole law checked at k = 9..16; 5 data seeds x 3 systems,
   `poly` and `mlp`): the a19 dispersion errors are relative L2 norms over K = 1..8 and K' = 9..16, so (b) reads
      disp_out <= gamma * disp_in * ||lambda||_K / ||lambda||_K'.
   It applies to `poly` (the law is in M up to the smooth Re cap, < 1e-6 here); `mlp` is outside M and is not
   bound;
3. sharpness: the LP optimum is attained by a law in M whose continuation equals C(k) times its in-band maximum;
4. post hoc illustration for the deep KdV-Burgers result (a47): C(k) for the probe's fits, Re on {1, k^2} and Im
   on {k, k^3}, from k = 2..8.

**Predictions** (written before running; the bound is a theorem, so 1 and 3 test the implementation and the
assumptions of a19's layer, not the mathematics).

1. (b) holds in all 15 `poly` runs of a19.
2. The bound is not tight on a19: the observed ratio disp_out / disp_in is at most half the bound in at least 12 of
   the 15 `poly` runs.
3. `mlp` violates the `poly` bound in at least 12 of 15 runs (the class matters, not the fitting).
4. At k = 16 from k = 2..8, C_im for {k, k^3} exceeds C_re for {1, k^2}.

    python experiments/A/theory/a51_identifiability.py      # results/a51_identifiability.md / .json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "A" / "layer"))
import a1_dispersion as A  # noqa: E402

OUT = HERE / "results" / "a51_identifiability.json"
K_IN, K_OUT = np.arange(1, 9, dtype=float), np.arange(9, 17, dtype=float)
CLASSES = {  # a19's layers (k_ref does not change the spans)
    "diff/adr": dict(re=(0, 2, 4), im=(1, 3)),
    "beam": dict(re=(0, 2, 4), im=(1, 2, 3)),
}


def basis(ks, powers):
    return np.stack([np.asarray(ks, float) ** p for p in powers], 1)


def C(k, ks, powers):
    """max |p(k)| over p in span{k^p} with max_ks |p| <= 1, and the maximizing coefficients (LP)."""
    A_, phi = basis(ks, powers), basis([k], powers)[0]
    r = linprog(-phi, A_ub=np.vstack([A_, -A_]), b_ub=np.ones(2 * len(ks)), bounds=[(None, None)] * len(powers))
    assert r.status == 0, r.message
    return float(-r.fun), r.x


def gamma(ks_in, ks_out, powers):
    a, b = basis(ks_in, powers), basis(ks_out, powers)
    return float(np.sqrt(eigh(b.T @ b, a.T @ a, eigvals_only=True)[-1]))


def true_poles(system, ks):
    if system == "beam":
        return np.stack([0.04j * ks ** 2, -0.04j * ks ** 2])
    return A.lam(ks, **A.SYSTEMS[system])[None]


def main():
    res = dict(C={}, gamma={}, a19=[], sharp={}, kdv={})
    for name, cl in CLASSES.items():
        g = max(gamma(K_IN, K_OUT, cl["re"]), gamma(K_IN, K_OUT, cl["im"]))
        res["gamma"][name] = g
        res["C"][name] = {part: {int(k): C(k, K_IN, cl[part])[0] for k in K_OUT} for part in ("re", "im")}
    # 2. a19
    a19 = json.loads((ROOT / "experiments/A/layer/results/a19_mlp_band.json").read_text())
    for r in a19:
        s = r["system"]
        g = res["gamma"]["beam" if s == "beam" else "diff/adr"]
        lin, lout = (np.linalg.norm(true_poles(s, K)) for K in (K_IN, K_OUT))
        bound = g * float(r["disp_in"]) * lin / lout
        res["a19"].append(dict(system=s, seed=int(r["seed"]), kind=r["kind"], disp_in=float(r["disp_in"]),
                               disp_out=float(r["disp_out"]), bound=bound, ratio=float(r["disp_out"]) / bound))
    # 3. sharpness: the LP maximizer, evaluated
    for name, cl in CLASSES.items():
        for part in ("re", "im"):
            c, x = C(16.0, K_IN, cl[part])
            ins = np.abs(basis(K_IN, cl[part]) @ x).max()
            out = abs(basis([16.0], cl[part])[0] @ x)
            res["sharp"][f"{name} {part}"] = dict(C=c, attained=float(out / ins))
    # 4. deep KdV probe fits (post hoc illustration)
    k2 = np.arange(2, 9, dtype=float)
    res["kdv"] = {f"{lab} k={k}": C(float(k), k2, pw)[0] for lab, pw in (("Re {1,k^2}", (0, 2)), ("Im {k,k^3}", (1, 3)))
                  for k in (9, 12, 14, 16)}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))

    P = [r for r in res["a19"] if r["kind"] == "poly"]
    Mx = [r for r in res["a19"] if r["kind"] == "mlp"]
    lines = ["# (A) a51: identifiability and the continuation bound", "",
             "In band K = 1..8, out of band K' = 9..16 (a19's sets).", "",
             "| class | gamma(K, K') | C_re(12) | C_re(16) | C_im(12) | C_im(16) |", "|---|---|---|---|---|---|"]
    for name in CLASSES:
        c = res["C"][name]
        lines.append(f"| {name} | {res['gamma'][name]:.1f} | {c['re'][12]:.1f} | {c['re'][16]:.1f} | "
                     f"{c['im'][12]:.1f} | {c['im'][16]:.1f} |")
    lines += ["", "a19 (disp_out against the bound gamma * disp_in * ||lambda||_K / ||lambda||_K'):", "",
              "| system | kind | seed | disp_in | disp_out | bound | disp_out / bound |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['system']} | {r['kind']} | {r['seed']} | {r['disp_in']:.2e} | {r['disp_out']:.2e} | "
              f"{r['bound']:.2e} | {r['ratio']:.3f} |" for r in res["a19"]]
    lines += ["", f"poly: bound holds in {sum(r['ratio'] <= 1 for r in P)} / {len(P)}; ratio <= 0.5 in "
              f"{sum(r['ratio'] <= 0.5 for r in P)} / {len(P)}; max ratio {max(r['ratio'] for r in P):.3f}",
              f"mlp: violates the poly bound in {sum(r['ratio'] > 1 for r in Mx)} / {len(Mx)}", "",
              "Sharpness (LP maximizer at k = 16: |p(16)| / max_K |p| against C):", ""]
    lines += [f"- {n}: C = {v['C']:.2f}, attained {v['attained']:.2f}" for n, v in res["sharp"].items()]
    lines += ["", "Deep KdV-Burgers probe fits from k = 2..8 (post hoc illustration):", ""]
    lines += [f"- {n}: C = {v:.1f}" for n, v in res["kdv"].items()]
    (OUT.with_suffix(".md")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
