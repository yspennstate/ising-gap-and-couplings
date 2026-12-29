"""Compares the formulas of certdef.py and cert3.py with the definitions.

At random rational couplings the forms Q_S are computed from the sixteen states
of four spins in rational arithmetic, and compared with numerator divided by
denominator. The number of points is 60, or the first argument.
"""
import random
import sys
from fractions import Fraction as F
from itertools import product

from cert3 import num
from certdef import build

PAIRS = list(product((1, -1), repeat=2))    # the spins at c and d


def flip(s, i):
    return tuple(-q if j == i else q for j, q in enumerate(s))


def definitions(x, w, y, v, z):
    """The seven forms, times 2 or 4 where chi occurs once or twice."""
    # The sites are a, b, c, d = 0, 1, 2, 3.
    X = {(0, 2): x, (0, 3): w, (1, 2): y, (1, 3): v, (2, 3): z}
    states = list(product((1, -1), repeat=4))
    weight = {}
    for s in states:
        t = F(1)
        for (i, j), q in X.items():
            if s[i] == s[j]:
                t *= q
        weight[s] = t
    total = sum(weight.values())
    pi = {s: t/total for s, t in weight.items()}

    def change(s, i):
        """The conditional probability of the opposite spin at i."""
        return pi[flip(s, i)]/(pi[s] + pi[flip(s, i)])

    def var(s, i):
        return 4*change(s, i)*(1 - change(s, i))

    def R(i, j):
        return sum(pi[s]*s[i]*s[j] for s in states)

    V = [sum(pi[s]*var(s, i) for s in states) for i in range(4)]
    minus = [s for s in states if s[0] == 1 and s[1] == -1]
    mass = sum(pi[s] for s in minus)
    theta = {s[2:]: pi[s]/mass for s in minus}
    W = ([{s[2:]: theta[s[2:]]*4*change(s, i)**2 for s in minus} for i in (0, 1)]
         + [{s[2:]: theta[s[2:]]*var(s, i) for s in minus} for i in (2, 3)])
    O = [sum(q.values()) for q in W]

    def D(u):
        half = {s: (u[s] + u[(-s[0], -s[1])])/F(2) for s in PAIRS}
        return [{s: max(half[s], F(0)) for s in PAIRS},
                {s: max(-half[s], F(0)) for s in PAIRS},
                {s: (u[(1, s[1])] - u[(-1, s[1])])/F(2) for s in PAIRS},
                {s: (u[(s[0], 1)] - u[(s[0], -1)])/F(2) for s in PAIRS}]

    def Q(S, u, q):
        A, B = D(u), D(q)

        def mean(i, f):
            return sum(W[i][s]*f[s] for s in PAIRS)/O[i]

        r = sum(sum(W[i][s]*A[i][s]*B[i][s] for s in PAIRS)/(V[i] if i in S else O[i])
                for i in range(4))
        r += sum(R(i, j)*(mean(i, A[i])*mean(j, B[j]) + mean(j, A[j])*mean(i, B[i]))
                 for i in range(4) for j in range(i + 1, 4))
        return r - sum(theta[s]*u[s]*q[s] for s in PAIRS)

    one = {s: F(1) for s in PAIRS}
    spin_c = {s: F(s[0]) for s in PAIRS}
    chi = {s: F(s == (1, 1)) for s in PAIRS}
    omega = {s: F(s == (-1, -1)) for s in PAIRS}
    g = {s: 1 - 2*omega[s] for s in PAIRS}
    h = {s: 2*chi[s] - 1 for s in PAIRS}
    return {'E1': 2*Q({0}, chi, one), 'E2': 2*Q({2}, chi, spin_c),
            'E3': 4*Q({0, 2}, chi, chi), 'E4': Q(set(), g, one),
            'E5': Q(set(), g, spin_c), 'E6': Q(set(), g, g),
            'E7': 2*Q({3}, chi, h)}


def denominators(x, w, y, v, z):
    """Products of polynomials with positive coefficients; see certdef.py."""
    U = x*w + 1
    T = x + w
    Up = y*v + 1
    Tp = y + v
    E1 = x*w*y*v + 1
    E2 = x*y + w*v
    sm = z*(x*w + y*v) + x*v + w*y
    s0 = z*U*Up + T*Tp
    na = z*Up*T + Tp*U
    Da = z*E1*T*T + E2*U*U
    Db = z*E1*Tp*Tp + E2*Up*Up
    Dc = w*(x + z*y) + v*(z*x + y)
    Dd = x*(w + z*v) + y*(z*w + v)
    q1, q2, q3, q4 = z*x*y + 1, x*y + z, z*x + y, x + z*y
    Lc = w*v*q2*q3*q4 + q1*q3*q4 + w*q1*q2*q4 + v*q1*q2*q3
    p1, p2, p3, p4 = z*w*v + 1, w*v + z, z*w + v, w + z*v
    Ld = x*y*p2*p3*p4 + p1*p3*p4 + x*p1*p2*p4 + y*p1*p2*p3
    return {'E1': U*sm*na*s0*Dc*Dd, 'E2': sm*Lc*s0*Da*Dd,
            'E3': U*sm*na*s0*Da*Dc*Dd*Lc, 'E4': Da*s0*sm*Dc*Dd,
            'E5': s0*Da*Dc*Dd*sm, 'E6': s0*Da*Dc*Dd,
            'E7': sm*Ld*s0*Da*Db*Dc*Dd}


def main():
    random.seed(11)
    points = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    for _ in range(points):
        X = [1 + F(random.randrange(0, 400), random.randrange(1, 60)) for _ in range(5)]
        value = definitions(*X)
        den = denominators(*X)
        formula = {k: f() for k, f in build(*X).items()}
        formula['E3'] = num(*X)
        for k in value:
            if den[k] <= 0 or value[k]*den[k] != formula[k]:
                print('MISMATCH', k, X)
                return 1
    print('the 7 formulas agree with the definitions at', points, 'random rational points')
    return 0


if __name__ == '__main__':
    sys.exit(main())
