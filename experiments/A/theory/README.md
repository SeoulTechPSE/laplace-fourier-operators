# (A) Theory companions

## Identifiability and the continuation bound (2026-11-25, a51)

`a51_identifiability.py` → `results/a51_identifiability.md` (predictions bf765cd). No training. Paper 1,
@sec-ident: for pole laws in a class spanned by powers of k (a Haar system on k > 0), m excited wavenumbers identify
an m-coefficient law at every k; free per-index poles are not identified outside the excited set; the continuation
error satisfies |e(k)| ≤ C(k; K) max_K |e| and ||e||_K' ≤ γ ||e||_K, with constants computed here (LP and
generalized eigenvalue).

| class (a19 layer), K = 1..8 → 9..16 | γ | C_re(16) | C_im(16) |
|---|---|---|---|
| Re {1, k², k⁴}, Im {k, k³} | 68.7 | 100.9 | 26.0 |
| Re {1, k², k⁴}, Im {k, k², k³} (beam) | 68.7 | 100.9 | 87.3 |

**Predictions against results: four of four hold.**
1. Held. The bound holds in all 15 polynomial runs of a19.
2. Held. The observed ratio is ≤ half the bound in 15 of 15 (shares 0.15–0.46).
3. Held. The MLP exceeds the polynomial bound in 15 of 15 (2.1–28×).
4. Held. From k = 2..8 to k = 16: C_im = 26.0 for {k, k³} against C_re = 7.4 for {1, k²} (post hoc illustration
   for a47's shorter dispersive continuation).

Sharpness: the LP maximizers attain C exactly. Under one second.
