"""First program for the inequality V_m (1 + 1/q)/2 >= V_a.

This is the case gamma = 1 of the first inequality in Step 4 of the proof for
two common neighbours c and d.

Let A, B be the fields of a and b, with the two values
  A+ = h_c + h_d,  A- = h_c - h_d,  B+ = k_c + k_d,  B- = k_c - k_d,
according to whether the spins at c and d are equal or different, and let
h_c = 2 k_c + s and k_d = 2 h_d + t. The effective coupling of c and d is J
(theta in the paper), and Z = e^{2J}.

A polynomial is a dictionary {exponents: coefficient}, where the exponents are
those of e^{k_c}, e^s, e^{h_d}, e^t and Z, and the first four may be negative.
In terms of
  a, a1 = 2 cosh A+, 2 cosh A-,   b, b1 = 2 cosh B+, 2 cosh B-,
  d, d1 = 2 cosh(A+ - B+), 2 cosh(A- - B-),
the difference of the two sides, times a positive factor, is the polynomial
returned by build().
"""
import math
import random
import sys
from math import cosh, exp, sinh

import numpy as np


def mul(p, q):
    r = {}
    if len(p) < len(q):
        p, q = q, p
    for e2, c2 in q.items():
        for e1, c1 in p.items():
            e = tuple(i + j for i, j in zip(e1, e2))
            r[e] = r.get(e, 0) + c1*c2
    return {e: c for e, c in r.items() if c}


def add(p, q, m=1):
    r = dict(p)
    for e, c in q.items():
        r[e] = r.get(e, 0) + m*c
    return {e: c for e, c in r.items() if c}


def prod(*factors):
    r = factors[0]
    for p in factors[1:]:
        r = mul(r, p)
    return r


def two_cosh(v):
    """2 cosh of the linear form with coefficients v in k_c, s, h_d, t."""
    return {tuple(v) + (0,): 1, tuple(-i for i in v) + (0,): 1}


Z = {(0, 0, 0, 0, 1): 1}
EIGHT = {(0, 0, 0, 0, 0): 8}

A_PLUS, A_MINUS = (2, 1, 1, 0), (2, 1, -1, 0)
B_PLUS, B_MINUS = (1, 0, 2, 1), (1, 0, -2, -1)
D_PLUS, D_MINUS = (1, 1, -1, -1), (1, 1, 1, 1)      # A - B


def build():
    a, a1 = two_cosh(A_PLUS), two_cosh(A_MINUS)
    b, b1 = two_cosh(B_PLUS), two_cosh(B_MINUS)
    d, d1 = two_cosh(D_PLUS), two_cosh(D_MINUS)
    # E = 4 (cosh^2 A+ + 2 sinh^2 B+), and E1 is the same for A-, B-.
    E = add(add(mul(a, a), mul(b, b), 2), EIGHT, -1)
    E1 = add(add(mul(a1, a1), mul(b1, b1), 2), EIGHT, -1)
    s = add(mul(Z, d1), d)
    tau = add(prod(Z, d1, a, a, E1), prod(d, a1, a1, E))
    left = prod(add(tau, prod(s, E, E1)), s, add(prod(Z, a, b), mul(a1, b1)), mul(a, a1))
    right = prod(tau, add(mul(Z, d), d1), mul(d, d1), add(prod(Z, b, a1), mul(b1, a)))
    return add(left, right, -2)


def expand(F):
    """Coefficients in e^{2 k_c} - 1, e^{2s} - 1, e^{2 h_d} - 1, e^{2t} - 1, Z - 1.

    F is first multiplied by a monomial that makes the lowest exponents 0.
    """
    exponents = np.array(list(F.keys()))
    exponents = exponents - exponents.min(0)
    step = np.array([2, 2, 2, 2, 1])
    assert not np.any(exponents % step)
    exponents //= step
    shape = exponents.max(0) + 1
    T = np.zeros(shape, object)
    T[tuple(exponents.T)] = list(F.values())
    for axis in range(5):
        n = shape[axis]
        binomial = np.array([[math.comb(j, i) for j in range(n)] for i in range(n)], object)
        T = np.moveaxis(np.tensordot(binomial, T, axes=(1, axis)), 0, axis)
    return T


def value(F, x):
    return sum(c*math.prod(x[i]**e[i] for i in range(5)) for e, c in F.items())


def report(T):
    nonzero = sum(1 for c in T.ravel() if c != 0)
    negative = sum(1 for c in T.ravel() if c < 0)
    print('nonzero coefficients', nonzero, ' negative', negative)
    return 0 if negative == 0 else 1


def compare(F):
    """Floating-point comparison of F with the definition at a random point.

    Up to the factor 2 S2 N2, the difference of the two sides is lhs, where
    V_m = S1/S2, q = T/S1 and V_a = N1/N2.
    """
    kc, s, hd, t, J = [random.random() for _ in range(5)]
    hc = 2*kc + s
    kd = 2*hd + t
    S1 = S2 = T = N1 = N2 = 0
    factor = 2**10*exp(3*J)
    for q in (1, -1):
        A = hc + q*hd
        B = kc + q*kd
        g = exp(J*q)
        S1 += g/cosh(A - B)
        S2 += g*cosh(A - B)
        T += g/cosh(A - B)/(1 + 2*sinh(B)**2/cosh(A)**2)
        N1 += g*cosh(B)/cosh(A)
        N2 += g*cosh(A)*cosh(B)
        factor *= cosh(A - B)**2*(cosh(A)**2 + 2*sinh(B)**2)*cosh(A)
    lhs = (S1 + S1*S1/T)*N2 - 2*S2*N1
    ratio = value(F, [exp(kc), exp(s), exp(hd), exp(t), exp(2*J)])/(lhs*T*factor)
    print('ratio to the definition (should be 1): %.12f' % ratio)


def main():
    F = build()
    for _ in range(3):
        compare(F)
    return report(expand(F))


if __name__ == '__main__':
    sys.exit(main())
