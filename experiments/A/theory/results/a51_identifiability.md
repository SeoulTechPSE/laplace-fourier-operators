# (A) a51: identifiability and the continuation bound

In band K = 1..8, out of band K' = 9..16 (a19's sets).

| class | gamma(K, K') | C_re(12) | C_re(16) | C_im(12) | C_im(16) |
|---|---|---|---|---|---|
| diff/adr | 68.7 | 24.3 | 100.9 | 9.0 | 26.0 |
| beam | 68.7 | 24.3 | 100.9 | 23.5 | 87.3 |

a19 (disp_out against the bound gamma * disp_in * ||lambda||_K / ||lambda||_K'):

| system | kind | seed | disp_in | disp_out | bound | disp_out / bound |
|---|---|---|---|---|---|---|
| diff | poly | 0 | 2.07e-04 | 4.20e-04 | 2.75e-03 | 0.153 |
| diff | mlp | 0 | 9.41e-03 | 4.82e-01 | 1.25e-01 | 3.855 |
| diff | poly | 1 | 4.43e-04 | 2.01e-03 | 5.89e-03 | 0.341 |
| diff | mlp | 1 | 2.16e-03 | 5.04e-01 | 2.87e-02 | 17.571 |
| diff | poly | 2 | 9.35e-05 | 3.18e-04 | 1.24e-03 | 0.257 |
| diff | mlp | 2 | 1.24e-03 | 4.68e-01 | 1.65e-02 | 28.321 |
| diff | poly | 3 | 3.81e-04 | 1.26e-03 | 5.06e-03 | 0.250 |
| diff | mlp | 3 | 6.20e-03 | 5.31e-01 | 8.23e-02 | 6.447 |
| diff | poly | 4 | 4.82e-04 | 1.69e-03 | 6.40e-03 | 0.264 |
| diff | mlp | 4 | 4.00e-03 | 5.46e-01 | 5.31e-02 | 10.298 |
| adr | poly | 0 | 2.90e-04 | 1.32e-03 | 5.73e-03 | 0.230 |
| adr | mlp | 0 | 5.30e-04 | 1.58e-01 | 1.05e-02 | 15.084 |
| adr | poly | 1 | 5.67e-04 | 2.17e-03 | 1.12e-02 | 0.194 |
| adr | mlp | 1 | 3.20e-03 | 1.34e-01 | 6.32e-02 | 2.113 |
| adr | poly | 2 | 3.53e-04 | 1.96e-03 | 6.98e-03 | 0.281 |
| adr | mlp | 2 | 1.07e-03 | 3.23e-01 | 2.11e-02 | 15.306 |
| adr | poly | 3 | 9.10e-04 | 4.64e-03 | 1.80e-02 | 0.258 |
| adr | mlp | 3 | 3.69e-03 | 3.33e-01 | 7.28e-02 | 4.573 |
| adr | poly | 4 | 3.99e-04 | 1.32e-03 | 7.88e-03 | 0.167 |
| adr | mlp | 4 | 1.39e-03 | 3.18e-01 | 2.74e-02 | 11.609 |
| beam | poly | 0 | 7.28e-05 | 2.18e-04 | 9.66e-04 | 0.226 |
| beam | mlp | 0 | 6.67e-03 | 2.69e-01 | 8.86e-02 | 3.042 |
| beam | poly | 1 | 2.42e-04 | 6.88e-04 | 3.21e-03 | 0.214 |
| beam | mlp | 1 | 7.26e-03 | 3.42e-01 | 9.64e-02 | 3.541 |
| beam | poly | 2 | 2.22e-04 | 4.27e-04 | 2.95e-03 | 0.145 |
| beam | mlp | 2 | 6.99e-03 | 2.99e-01 | 9.29e-02 | 3.224 |
| beam | poly | 3 | 1.70e-04 | 1.04e-03 | 2.26e-03 | 0.462 |
| beam | mlp | 3 | 6.63e-03 | 3.66e-01 | 8.80e-02 | 4.162 |
| beam | poly | 4 | 8.38e-05 | 4.56e-04 | 1.11e-03 | 0.410 |
| beam | mlp | 4 | 5.80e-03 | 3.76e-01 | 7.70e-02 | 4.876 |

poly: bound holds in 15 / 15; ratio <= 0.5 in 15 / 15; max ratio 0.462
mlp: violates the poly bound in 15 / 15

Sharpness (LP maximizer at k = 16: |p(16)| / max_K |p| against C):

- diff/adr re: C = 100.92, attained 100.92
- diff/adr im: C = 26.00, attained 26.00
- beam re: C = 100.92, attained 100.92
- beam im: C = 87.33, attained 87.33

Deep KdV-Burgers probe fits from k = 2..8 (post hoc illustration):

- Re {1,k^2} k=9: C = 1.6
- Re {1,k^2} k=12: C = 3.7
- Re {1,k^2} k=14: C = 5.4
- Re {1,k^2} k=16: C = 7.4
- Im {k,k^3} k=9: C = 2.3
- Im {k,k^3} k=12: C = 9.0
- Im {k,k^3} k=14: C = 16.2
- Im {k,k^3} k=16: C = 26.0
