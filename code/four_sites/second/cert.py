"""Second program for the seven inequalities (E1) to (E7) on four sites.

The numerators are built from the definitions of W_v, O_v, V_v, R_ij and Q_S by
arithmetic with rational functions in X_1, ..., X_5 = e^{2J} for the couplings
J_ac, J_ad, J_bc, J_bd, J_cd. They are compared with an evaluation in rational
arithmetic at three random integer points. Then X_i = 1 + t_i is substituted
and the coefficients are counted, first without and then with the division into
the cases X_3 >= X_4 and X_4 >= X_3.

The names of the inequalities to be treated can be given as arguments.
"""
import itertools
import random
import sys
import time
from fractions import Fraction as Fr
from math import comb, gcd

import numpy as np

N = 5
ONE = {(0,)*N: 1}

# ---------------------------------------------------------------------------
# Polynomials are dictionaries {exponents: coefficient}.


def poly_add(p, q, s=1):
    r = dict(p)
    for k, c in q.items():
        r[k] = r.get(k, 0) + s*c
        if r[k] == 0:
            del r[k]
    return r


def poly_mul(p, q):
    r = {}
    for a, c in p.items():
        for b, d in q.items():
            k = tuple(i + j for i, j in zip(a, b))
            r[k] = r.get(k, 0) + c*d
    return {k: c for k, c in r.items() if c}


def poly_sum(polys):
    r = {}
    for p in polys:
        r = poly_add(r, p)
    return r


def primitive(p):
    """Write p as content * monomial * primitive polynomial."""
    g = 0
    for c in p.values():
        g = gcd(g, c)
    m = tuple(min(k[i] for k in p) for i in range(N))
    return g, m, {tuple(a - b for a, b in zip(k, m)): c//g for k, c in p.items()}


# ---------------------------------------------------------------------------
# Rational functions are kept in factored form.

FACTORS = {}    # frozenset of the items of a primitive polynomial -> polynomial


class R:
    """scalar * monomial * num * product of powers of polynomials in FACTORS."""

    def __init__(self, num, mono=(0,)*N, f=None, scalar=Fr(1)):
        self.num = num
        self.mono = mono
        self.f = f or {}
        self.scalar = scalar

    def __mul__(self, other):
        if not isinstance(other, R):
            other = R(dict(ONE), scalar=Fr(other))
        f = dict(self.f)
        for k, e in other.f.items():
            f[k] = f.get(k, 0) + e
            if f[k] == 0:
                del f[k]
        mono = tuple(i + j for i, j in zip(self.mono, other.mono))
        return R(poly_mul(self.num, other.num), mono, f, self.scalar*other.scalar)

    def as_factor(self):
        """The same function with its numerator moved into the factors."""
        g, m, p = primitive(self.num)
        mono = tuple(i + j for i, j in zip(self.mono, m))
        f = dict(self.f)
        if p != ONE:
            key = frozenset(p.items())
            FACTORS[key] = p
            f[key] = f.get(key, 0) + 1
            if f[key] == 0:
                del f[key]
        return R(dict(ONE), mono, f, self.scalar*g)

    def inv(self):
        t = self.as_factor()
        return R(dict(ONE), tuple(-i for i in t.mono),
                 {k: -e for k, e in t.f.items()}, 1/t.scalar)


def factor(p):
    return R(p).as_factor()


def is_zero(r):
    return not r.num or r.scalar == 0


def common(rs):
    """Nonzero terms, common exponents of factors and monomial, denominator."""
    rs = [r for r in rs if not is_zero(r)]
    keys = set().union(*[r.f.keys() for r in rs])
    e = {k: min(r.f.get(k, 0) for r in rs) for k in keys}
    m = tuple(min(r.mono[i] for r in rs) for i in range(N))
    den = 1
    for r in rs:
        den = den*r.scalar.denominator//gcd(den, r.scalar.denominator)
    return rs, e, m, den


def add_over_common_denominator(rs):
    rs, e, m, den = common(rs)
    total = {}
    for r in rs:
        p = {tuple(i + j - k for i, j, k in zip(q, r.mono, m)): c*int(r.scalar*den)
             for q, c in r.num.items()}
        for k in e:
            for _ in range(r.f.get(k, 0) - e[k]):
                p = poly_mul(p, FACTORS[k])
        total = poly_add(total, p)
    return R(total, m, {k: x for k, x in e.items() if x}, Fr(1, den))


def add(rs):
    """Sum of rational functions. Terms with equal factors are added first."""
    rs = [r for r in rs if not is_zero(r)]
    if not rs:
        return R({})
    while True:
        groups = {}
        for r in rs:
            groups.setdefault(frozenset(r.f.items()), []).append(r)
        if len(groups) == len(rs):
            return add_over_common_denominator(rs)
        rs = []
        for g in groups.values():
            r = add_over_common_denominator(g) if len(g) > 1 else g[0]
            if is_zero(r):
                continue
            p = primitive(r.num)[2]
            if frozenset(p.items()) in FACTORS or p == ONE:
                r = r.as_factor()
            rs.append(r)


# ---------------------------------------------------------------------------
# Arrays of coefficients, for the last sum and the substitutions.


def dense_mul(A, B):
    shape = tuple(a + max(k[i] for k in B) for i, a in enumerate(A.shape))
    C = np.zeros(shape, dtype=A.dtype)
    for k, c in B.items():
        C[tuple(slice(i, i + a) for i, a in zip(k, A.shape))] += A*c
    return C


def norm1(p):
    return sum(abs(c) for c in p.values())


def numerator(rs):
    """Numerator of the sum of rs over the common denominator.

    64-bit integers are used only if the sum of the absolute values of all
    coefficients is below 2^62.
    """
    rs, e, m, den = common(rs)
    bound = 0
    for r in rs:
        b = norm1(r.num)*abs(int(r.scalar*den))
        for k in e:
            b *= norm1(FACTORS[k])**(r.f.get(k, 0) - e[k])
        bound += b
    dtype = np.int64 if bound < 2**62 else object
    parts = []
    for r in rs:
        factors = [r.num]
        for k in e:
            factors += [FACTORS[k]]*(r.f.get(k, 0) - e[k])
        factors.sort(key=len)
        A = np.zeros((1,)*N, dtype=dtype)
        A[(0,)*N] = int(r.scalar*den)
        A = dense_mul(A, {tuple(i - j for i, j in zip(r.mono, m)): 1})
        for p in factors:
            A = dense_mul(A, p)
        parts.append(A)
    shape = tuple(max(A.shape[i] for A in parts) for i in range(N))
    total = np.zeros(shape, dtype=dtype)
    for A in parts:
        total[tuple(slice(0, a) for a in A.shape)] += A
    return trim(total), e, m, den


def trim(A):
    for i in range(N):
        while A.shape[i] > 1 and not np.any(np.take(A, A.shape[i] - 1, axis=i)):
            A = np.take(A, range(A.shape[i] - 1), axis=i)
    return A


def shift(A):
    """Substitute X_i = 1 + t_i for all i."""
    A = A.astype(object)
    for axis in range(N):
        B = np.moveaxis(A, axis, 0)
        n = B.shape[0]
        for i in range(n - 1):
            for j in range(n - 2, i - 1, -1):
                B[j] = B[j] + B[j + 1]
    return A


def split(A, big, small):
    """Substitute t_big = t_small + t. The axes become t, t_small, the others."""
    B = np.moveaxis(A, (big, small), (0, 1))
    n1, n2 = B.shape[:2]
    C = np.zeros((n1, n1 + n2 - 1) + B.shape[2:], dtype=object)
    for i in range(n1):
        for k in range(i + 1):
            C[k, i - k:i - k + n2] += comb(i, k)*B[i]
    return C


def dense_value(A, point):
    for a in point:
        r = 0
        for i in range(A.shape[0] - 1, -1, -1):
            r = r*a + A[i]
        A = r
    return A


# ---------------------------------------------------------------------------
# The quantities of the paper. The sites are a, b, c, d = 0, 1, 2, 3.

PAIRS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]    # the spins at c and d
STATES = list(itertools.product((1, -1), repeat=4))


def weight(a, b, c, d):
    """The weight of a state, a monomial in X_1, ..., X_5."""
    return {(int(a == c), int(a == d), int(b == c), int(b == d), int(c == d)): 1}


def flip(s, i):
    return s[:i] + (-s[i],) + s[i + 1:]


theta_total = factor(poly_sum([weight(1, -1, *s) for s in PAIRS]))
theta = {s: R(weight(1, -1, *s))*theta_total.inv() for s in PAIRS}
total_weight = factor(poly_sum([weight(*s) for s in STATES]))


def conditional_variance(s, i):
    p, q = weight(*s), weight(*flip(s, i))
    d = factor(poly_add(p, q)).inv()
    return R(p)*R(q)*d*d*4


def mean_variance(i):
    terms = [R(weight(*s))*conditional_variance(s, i) for s in STATES]
    return (add(terms)*total_weight.inv()).as_factor()


def correlation(i, j):
    p = {}
    for s in STATES:
        p = poly_add(p, weight(*s), s[i]*s[j])
    return R(p).as_factor()*total_weight.inv()


V = [mean_variance(i) for i in range(4)]
CORR = {(i, j): correlation(i, j) for i in range(4) for j in range(4) if i != j}
W = {}
for s in PAIRS:
    p, q = weight(1, 1, *s), weight(-1, 1, *s)
    one_minus_alpha = R(q)*factor(poly_add(p, q)).inv()
    W[0, s] = one_minus_alpha*one_minus_alpha*theta[s]*4
    p, q = weight(1, 1, *s), weight(1, -1, *s)
    beta = R(p)*factor(poly_add(p, q)).inv()
    W[1, s] = beta*beta*theta[s]*4
    for i in (2, 3):
        W[i, s] = theta[s]*conditional_variance((1, -1) + s, i)
O = [add([W[i, s] for s in PAIRS]).as_factor() for i in range(4)]


def D(i, u, s):
    w = u[s] + u[(-s[0], -s[1])]
    if i == 0:
        return Fr(max(w, 0))/2
    if i == 1:
        return Fr(max(-w, 0))/2
    k = i - 2
    plus, minus = list(s), list(s)
    plus[k], minus[k] = 1, -1
    return Fr(u[tuple(plus)] - u[tuple(minus)])/2


def Q_terms(S, u, v):
    """Rational functions with sum Q_S(u, v)."""
    out, mean_u, mean_v = [], [], []
    for i in range(4):
        diagonal = [W[i, s]*(D(i, u, s)*D(i, v, s)) for s in PAIRS
                    if D(i, u, s)*D(i, v, s) != 0]
        if diagonal:
            out.append(add(diagonal).as_factor()*(V[i] if i in S else O[i]).inv())
        for f, means in ((u, mean_u), (v, mean_v)):
            q = [W[i, s]*D(i, f, s) for s in PAIRS if D(i, f, s) != 0]
            means.append(add(q).as_factor()*O[i].inv() if q else None)
    for i in range(4):
        for j in range(i + 1, 4):
            c = [mean_u[a]*mean_v[b] for a, b in ((i, j), (j, i))
                 if mean_u[a] is not None and mean_v[b] is not None]
            if len(c) == 2 and c[0].f == c[1].f and c[0].mono == c[1].mono:
                c[0].scalar += c[1].scalar
                c = c[:1]
            out += [CORR[i, j]*q for q in c]
    out.append(add([theta[s]*(-Fr(u[s]*v[s])) for s in PAIRS if u[s]*v[s] != 0]))
    return out


def Q_value(S, u, v, X):
    """Q_S(u, v) at the point X, computed from the sixteen states."""
    def wt(s):
        return Fr(X[0]**(s[0] == s[2]) * X[1]**(s[0] == s[3]) * X[2]**(s[1] == s[2])
                  * X[3]**(s[1] == s[3]) * X[4]**(s[2] == s[3]))

    total = sum(wt(s) for s in STATES)
    pi = {s: wt(s)/total for s in STATES}
    mass = sum(pi[(1, -1) + s] for s in PAIRS)
    th = {s: pi[(1, -1) + s]/mass for s in PAIRS}

    def cond(s, i):
        return pi[s]/(pi[s] + pi[flip(s, i)])

    def var(s, i):
        return 4*cond(s, i)*(1 - cond(s, i))

    def corr(i, j):
        return sum(pi[s]*s[i]*s[j] for s in STATES)

    Vn = [sum(pi[s]*var(s, i) for s in STATES) for i in range(4)]
    Wn = ([{s: 4*cond((-1, 1) + s, 0)**2*th[s] for s in PAIRS},
           {s: 4*cond((1, 1) + s, 1)**2*th[s] for s in PAIRS}]
          + [{s: th[s]*var((1, -1) + s, i) for s in PAIRS} for i in (2, 3)])
    On = [sum(w.values()) for w in Wn]

    def means(f):
        return [sum(Wn[i][s]*D(i, f, s) for s in PAIRS)/On[i] for i in range(4)]

    mu, mv = means(u), means(v)
    q = sum(sum(Wn[i][s]*D(i, u, s)*D(i, v, s) for s in PAIRS)
            / (Vn[i] if i in S else On[i]) for i in range(4))
    q += sum(corr(i, j)*mu[i]*mv[j] for i in range(4) for j in range(4) if i != j)
    return q - sum(th[s]*u[s]*v[s] for s in PAIRS)


# ---------------------------------------------------------------------------

one = {s: 1 for s in PAIRS}
spin_c = {s: s[0] for s in PAIRS}
chi = {s: int(s == (1, 1)) for s in PAIRS}
g = {s: 1 - 2*int(s == (-1, -1)) for s in PAIRS}    # 1 - 2 omega
h = {s: 2*chi[s] - 1 for s in PAIRS}                # 2 chi - 1

# name: S, the two functions, the cases (None means that there is no division)
FIRST = ('X3>=X4', 2, 3)
SECOND = ('X4>=X3', 3, 2)
INEQUALITIES = {
    'E1': ((0,), chi, one, None),
    'E2': ((2,), chi, spin_c, None),
    'E3': ((0, 2), chi, chi, [FIRST]),
    'E4': ((), g, one, [FIRST, SECOND]),
    'E5': ((), g, spin_c, [FIRST, SECOND]),
    'E6': ((), g, g, [FIRST, SECOND]),
    'E7': ((3,), chi, h, None),
}


def poly_value(p, X):
    r = Fr(0)
    for k, c in p.items():
        q = Fr(c)
        for a, b in zip(X, k):
            q *= a**b
        r += q
    return r


def report(name, case, A):
    c = [int(x) for x in A.ravel() if x != 0]
    negative = sum(x < 0 for x in c)
    print('%s  %-11s nonzero %6d  negative %d' % (name, case, len(c), negative), flush=True)
    return negative == 0


def main():
    names = sys.argv[1:] or list(INEQUALITIES)
    random.seed(5)
    all_ok = True
    for name in names:
        start = time.time()
        S, u, v, cases = INEQUALITIES[name]
        A, e, m, den = numerator(Q_terms(S, u, v))
        # The other factors are polynomials with positive coefficients.
        assert all(min(FACTORS[k].values()) > 0 for k, x in e.items() if x != 0)
        for _ in range(3):
            X = [random.randint(2, 9) for _ in range(N)]
            value = Fr(int(dense_value(A.astype(object), X)), den)
            for k, x in e.items():
                value *= poly_value(FACTORS[k], X)**x
            for q, x in zip(X, m):
                value *= Fr(q)**x
            assert value == Q_value(S, u, v, X), (name, X)
        B = shift(A)
        t = [random.randint(1, 7) for _ in range(N)]
        assert dense_value(B, t) == dense_value(A.astype(object), [q + 1 for q in t])
        if cases is None:
            all_ok &= report(name, 'all', B)
        else:
            report(name, 'no division', B)
            for case, big, small in cases:
                C = split(B, big, small)
                # The axes of C are t, t_small, t_1, t_2, t_5.
                a = [random.randint(1, 5) for _ in range(N)]
                old = [a[2], a[3], 0, 0, a[4]]
                old[small] = a[1]
                old[big] = a[1] + a[0]
                assert dense_value(C, a) == dense_value(B, old)
                all_ok &= report(name, case, C)
        print('    %.1f s' % (time.time() - start), flush=True)
    print('all coefficients are nonnegative in the cases of the paper' if all_ok else 'FAILED')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
