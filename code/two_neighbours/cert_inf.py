"""First program for the inequality V_m >= V_a E_omega[1/kappa_a].

This is the slope condition in Step 4 of the proof for two common neighbours c
and d. The notation is that of cert_ia.py.

Here kappa_a = cosh(A + B) cosh(A - B) / cosh^2 A, and c, c1 are 2 cosh(A + B)
for equal and for different spins at c and d.
"""
import random
import sys
from math import cosh, exp

from cert_ia import (A_MINUS, A_PLUS, B_MINUS, B_PLUS, D_MINUS, D_PLUS, Z,
                     add, expand, mul, prod, report, two_cosh, value)

C_PLUS, C_MINUS = (3, 1, 3, 1), (3, 1, -3, -1)      # A + B


def build():
    a, a1 = two_cosh(A_PLUS), two_cosh(A_MINUS)
    b, b1 = two_cosh(B_PLUS), two_cosh(B_MINUS)
    d, d1 = two_cosh(D_PLUS), two_cosh(D_MINUS)
    c, c1 = two_cosh(C_PLUS), two_cosh(C_MINUS)
    s = add(mul(Z, d1), d)
    left = prod(s, s, add(prod(Z, a, b), mul(a1, b1)), mul(a, a1), mul(c, c1))
    right = prod(add(mul(Z, d), d1),
                 add(prod(Z, a, a, d1, d1, c1), prod(a1, a1, d, d, c)),
                 add(prod(Z, b, a1), mul(b1, a)))
    return add(left, right, -1)


def compare(F):
    """Floating-point comparison of F with the definition at a random point.

    Here V_m = S1/S2, E_omega[1/kappa_a] = T/S1 and V_a = N1/N2.
    """
    kc, s, hd, t, J = [random.random() for _ in range(5)]
    hc = 2*kc + s
    kd = 2*hd + t
    S1 = S2 = T = N1 = N2 = 0
    factor = 2**8*exp(3*J)
    for q in (1, -1):
        A = hc + q*hd
        B = kc + q*kd
        g = exp(J*q)
        S1 += g/cosh(A - B)
        S2 += g*cosh(A - B)
        T += g*cosh(A)**2/(cosh(A - B)**2*cosh(A + B))
        N1 += g*cosh(B)/cosh(A)
        N2 += g*cosh(A)*cosh(B)
        factor *= cosh(A - B)**2*cosh(A + B)*cosh(A)
    lhs = S1**2*N2 - S2*T*N1
    ratio = value(F, [exp(kc), exp(s), exp(hd), exp(t), exp(2*J)])/(lhs*factor)
    print('ratio to the definition (should be 1): %.12f' % ratio)


def main():
    F = build()
    for _ in range(3):
        compare(F)
    return report(expand(F))


if __name__ == '__main__':
    sys.exit(main())
