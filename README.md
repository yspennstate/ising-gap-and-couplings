# On the monotonicity of the spectral gap of Ising heat-bath dynamics in the couplings

Paper: [main.pdf](paper/main.pdf)

Yitzchak Shmalo

Take a ferromagnetic Ising model without external field on a finite graph, and let every spin be resampled at the times of a clock from its conditional law given the other spins. Peres asked whether the spectral gap of this dynamics is nonincreasing in every coupling. The question is in the book of Levin and Peres with contributions by Wilmer, *Markov Chains and Mixing Times*, second edition, Section 26.1, Question 2. Nacu stated it as a conjecture in *Glauber dynamics on the cycle is monotone* ([Probab. Theory Related Fields 127, 2003](https://doi.org/10.1007/s00440-003-0279-x)).

The paper proves this on at most four sites, for all couplings and all clock rates. For couplings of product form J_ij = w_i w_j and equal clocks, the gap is nonincreasing in every weight w_i and in every single coupling. If all couplings are positive, the gap is nonincreasing in each of them at low temperature. On every graph, raising one coupling at low temperature can raise the gap at most by a relative amount that is exponentially small in the inverse temperature.

The general question is open.

The paper is `paper/main.pdf`, with sources in `paper/`.

## Programs

Two steps of the proofs are polynomial inequalities, which are proved by expanding a polynomial and seeing that it has no negative coefficient. The programs in `code/` do this in exact integer arithmetic. There are two programs for each step, written separately. They need Python 3.8 or later. All except `four_sites/ident.py` and those in `two_neighbours/second/` also need NumPy. Run each program from its own folder.

Every program exits with status 0 if all its checks succeed and with status 1 or an error message otherwise. The times are for one core of a laptop computer.

### Four sites: `code/four_sites/`

These programs are for the seven inequalities (E1) to (E7) in the section on four sites. The variables are X_1, ..., X_5 = e^{2J} for the couplings J_ac, J_ad, J_bc, J_bd, J_cd. In the first program they are called `x, w, y, v, z`, in this order.

    python certall.py

It takes less than a minute. It uses `poly.py` (polynomials in five variables), `certdef.py` (the numerators of all inequalities but (E3)) and `cert3.py` (the numerator of (E3)). It expands the numerators and compares each expansion with a direct evaluation at three random points.

    python ident.py

It takes a few seconds. It compares the formulas in `certdef.py` and `cert3.py` with the definitions at 60 random rational points and prints

    the 7 formulas agree with the definitions at 60 random rational points

The second program is

    cd second
    python cert.py

It takes less than a minute. It builds the numerators from the definitions and compares them with a rational evaluation at three random integer points.

The numbers of nonzero coefficients should be as follows, with no negative coefficient.

| inequality | case | `certall.py` | `second/cert.py` |
|---|---|---:|---:|
| (E1) | all | 8383 | 5085 |
| (E2) | all | 23944 | 23944 |
| (E3) | X_3 >= X_4 | 140454 | 162608 |
| (E4) | X_3 >= X_4 | 11099 | 5138 |
| (E4) | X_4 >= X_3 | 11099 | 5138 |
| (E5) | X_3 >= X_4 | 10285 | 4626 |
| (E5) | X_4 >= X_3 | 9970 | 4459 |
| (E6) | X_3 >= X_4 | 5685 | 12499 |
| (E6) | X_4 >= X_3 | 5685 | 12499 |
| (E7) | all | 115487 | 115487 |

The two programs clear denominators differently, so the numbers need not agree. For (E3) to (E6) the second program also prints a line `no division`, for the expansion without the division into cases. There 3, 52, 31 and 23 coefficients are negative.

### Two common neighbours: `code/two_neighbours/`

These programs are for the theorem in which the sites a and b have only two neighbours c and d in the rest of the graph. The two inequalities are

- V_m (1 + 1/q)/2 >= V_a, the case gamma = 1,
- V_m >= V_a E_omega[1/kappa_a], the condition on the slope as gamma tends to infinity,

in the notation of the proof, where gamma = C_a / min(C_a, C_b). The effective coupling of c and d, theta in the paper, is called `J` in the programs.

    python cert_ia.py
    python cert_inf.py

Each of the two takes a few seconds. The first program treats the first inequality and prints 78383 nonzero coefficients, the second treats the second inequality and prints 37337. No coefficient is negative. Both also compare the polynomial with the definition in floating-point arithmetic at three random points, and print the ratio, which should be 1 up to rounding.

The second program is in the folder `second`:

    cd second
    python cert.py
    python cert2.py

Each of the two takes less than a minute. `cert.py` compares its formulas for both inequalities with the definitions in floating-point arithmetic at 2000 random points and expands them. `cert2.py` first divides out the common monomial factor. It gives 78383 and 37337 positive coefficients and no negative ones. In `cert.py` the monomial is not divided out, so the numbers are larger: 123675 and 48979.
