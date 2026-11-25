"""(A) a49 follow-up: extend the learning-rate sweep where a49 selected the upper edge of its grid.

a49 (lr 1e-3, 3e-3, 1e-2; pole lr x30) selected 1e-2 for P:hyb_even (validation 0.151, 0.098, 0.082), P:hyb_sum
(0.070, 0.047, 0.039) and F:hyb_even (0.060, 0.049, 0.039). This pass adds lr 3e-2 and 1e-1 for those three, at
a49's protocol (sweep 4000 steps with seed 0, selection by validation over the old and new points together; final
12000 steps, seeds 0-4). If a selection does not change, a49's five runs stand and are copied; otherwise five new
final runs replace them. F:hyb_sum (selected 3e-3, inside the grid) is copied unchanged. Results in
`results/a50_hybrid_lr_edge.json` / `.md`, in a49's format; a49's files are not changed.

**Predictions** (written before running; a49 values in parentheses; WPO from a42: P nRMSE 0.0450, F test 0.0239):

1. P:hyb_even: its mean nRMSE stays >= 0.040 (0.0473): the even hybrid does not close a quarter of the gap.
2. P:hyb_even: its mean dispersion error stays <= 0.35 (0.162).
3. P:hyb_sum: its mean nRMSE stays < 0.035 (0.0279) and its mean dispersion error > 0.5 (0.683).
4. F:hyb_even: its mean probe error outside the band stays > 0.2 (0.404) and its mean test > 0.030 (0.0358).
5. No job selects lr 1e-1.

    python experiments/A/deep/a50_hybrid_lr_edge.py [P:hyb_even P:hyb_sum F:hyb_even] [--summary]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a49_hybrid as X49  # noqa: E402

A49 = json.loads(X49.OUT.read_text())
X49.OUT = HERE / "results" / "a50_hybrid_lr_edge.json"
X49.SWEEP = X49.SWEEP + [dict(lr=lr, plr=30.0) for lr in (3e-2, 1e-1)]
JOBS = ["P:hyb_even", "P:hyb_sum", "F:hyb_even"]


def old_best(part, kind):
    rs = [r for r in A49["sweep"] if r["part"] == part and r["model"] == kind]
    return min(rs, key=lambda r: r["vali"])["cfg"]


def seed_file():
    """Copy a49's budgets, sweep and the F:hyb_sum runs once."""
    def init(o):
        if not o["sweep"]:
            o["budget"].update(A49["budget"])
            o["sweep"].extend(A49["sweep"])
            o["runs"].extend(r for r in A49["runs"] if (r["part"], r["model"]) == ("F", "hyb_sum"))
    X49.locked(init)


def copy_runs_if_unchanged(part, kind):
    def f(o):                    # selection from o: X49.best takes the lock again and would deadlock here
        rs = [r for r in o["sweep"] if r["part"] == part and r["model"] == kind]
        cfg = min(rs, key=lambda r: r["vali"])["cfg"]
        have = {r["seed"] for r in o["runs"] if r["part"] == part and r["model"] == kind}
        old = [r for r in A49["runs"] if r["part"] == part and r["model"] == kind and r["cfg"] == cfg]
        o["runs"].extend(r for r in old if r["seed"] not in have)
    X49.locked(f)


def sweep_only(part, kind, device):
    seeds = X49.SEEDS
    X49.SEEDS = ()
    try:
        X49.run(part, kind, device)
    finally:
        X49.SEEDS = seeds


def summarize():
    out = X49.locked(lambda o: None)
    print("selection (a49 -> a50):")
    for j in JOBS:
        p, k = j.split(":")
        old, new = old_best(p, k), X49.best(p, k)
        print(f"  {j}: {old} -> {new}", "(unchanged)" if old == new else "(changed)")
    X49.summarize()
    md = X49.OUT.with_suffix(".md")
    md.write_text(md.read_text().replace("# (A) a49:", "# (A) a50 (a49 with the lr sweep extended at its edge):", 1))


def main():
    jobs = [a for a in sys.argv[1:] if a in JOBS]
    if "--summary" not in sys.argv:
        device = torch.device("cuda")
        seed_file()
        for j in jobs or JOBS:
            part, kind = j.split(":")
            sweep_only(part, kind, device)
            copy_runs_if_unchanged(part, kind)
            X49.run(part, kind, device)      # final runs only if the selection changed
    summarize()


if __name__ == "__main__":
    main()
