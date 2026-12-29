"""Second program for the two inequalities

  static:  V_m (1 + 1/q)/2 >= V_a,
  slope:   V_m >= V_a E_omega[1/kappa_a].

The variables are p, s, r, t, z = e^{2 k_c}, e^{2s}, e^{2 h_d}, e^{2t}, e^{2J},
where h_c = 2 k_c + s, k_d = 2 h_d + t and J is the effective coupling of c and
d (theta in the paper). Each inequality is written as left >= right with two
polynomials. They are compared with the definitions in floating-point
arithmetic at 2000 random points. Then left - right is expanded in p - 1,
s - 1, r - 1, t - 1, z - 1 by one evaluation at powers of 2^128, from which the
coefficients are read off. The expansion is tested by its value at p = s = r =
t = z = 2 and by its value at a random point modulo 2^89 - 1.

cert2.py does the same after the common monomial factor is divided out.
"""
import math
import random
import sys
import time

NAMES = ('static', 'slope')


def build(p, s, r, t, z):
    """The pairs (left, right) for the two inequalities."""
    Kc = p              # e^{2 k_c}, and so on
    Hc = p*p*s
    Hd = r
    Kd = r*r*t
    A1 = Hc*Hd + 1
    A2 = Hc + Hd
    B1 = Kc*Kd + 1
    B2 = Kc + Kd
    D1 = Hc*Hd + Kc*Kd
    D2 = Hc*Kd + Hd*Kc
    P1 = Hc*Hd*Kc*Kd + 1
    P2 = Hc*Kc + Hd*Kd
    Q1 = 2*P1*D1 - Kc*Kd*A1*A1
    Q2 = 2*P2*D2 - Kc*Kd*A2*A2
    S = z*D2 + D1
    T = z*A1*A1*Q2*D2 + A2*A2*Q1*D1
    Na = z*A1*B1 + A2*B2
    Nm = z*D1 + D2
    U = z*B1*A2 + B2*A1
    static = (S*(S*Q1*Q2 + Kc*Kd*T)*Na*A1*A2, 2*T*Nm*U*D1*D2)
    T2 = z*A1*A1*P2*D2*D2 + A2*A2*P1*D1*D1
    slope = (S*S*Na*P1*P2*A1*A2, T2*Nm*U)
    return static, slope


def definitions(hc, hd, kc, kd, J):
    """V_m (1 + 1/q)/2, V_a and V_m / E_omega[1/kappa_a]."""
    cosh = math.cosh
    # The spins at c and d are equal or different, with weight e^J or e^{-J}.
    states = [(1, 1, math.exp(J)), (1, -1, math.exp(-J))]
    Zm = sum(e*cosh((hc - kc)*x + (hd - kd)*y) for x, y, e in states)
    w = [e/cosh((hc - kc)*x + (hd - kd)*y)/Zm for x, y, e in states]
    Vm = sum(w)
    kappa = [1 + math.sinh(kc*x + kd*y)**2/cosh(hc*x + hd*y)**2 for x, y, e in states]
    Z0 = sum(e*cosh(hc*x + hd*y)*cosh(kc*x + kd*y) for x, y, e in states)
    Va = sum(e*cosh(kc*x + kd*y)/cosh(hc*x + hd*y) for x, y, e in states)/Z0
    q = sum(a/(2*k - 1) for a, k in zip(w, kappa))/Vm
    mean = sum(a/k for a, k in zip(w, kappa))/Vm
    return Vm*(1 + 1/q)/2, Va, Vm/mean


def compare(points):
    """The number of points at which a comparison or an inequality fails."""
    bad = 0
    for _ in range(points):
        kc, s, hd, t, J = [random.random()*random.choice([.1, 1, 2]) for _ in range(5)]
        static, slope = build(*[math.exp(2*x) for x in (kc, s, hd, t, J)])
        left, Va, left_slope = definitions(2*kc + s, hd, kc, 2*hd + t, J)
        r1 = static[0]/static[1]
        r2 = slope[0]/slope[1]
        if (abs(r1/(left/Va) - 1) > 1e-9 or abs(r2/(left_slope/Va) - 1) > 1e-9
                or r1 < 1 - 1e-12 or r2 < 1 - 1e-12):
            bad += 1
    return bad


class Degrees:
    """Upper bounds for the degree in each variable."""

    def __init__(self, d):
        self.d = d

    def __mul__(self, other):
        if isinstance(other, int):
            return self
        return Degrees(tuple(x + y for x, y in zip(self.d, other.d)))

    __rmul__ = __mul__

    def __add__(self, other):
        if isinstance(other, int):
            return self
        return Degrees(tuple(max(x, y) for x, y in zip(self.d, other.d)))

    __radd__ = __add__
    __sub__ = __add__


def degree_bounds(k):
    variables = [Degrees(tuple(int(i == j) for j in range(5))) for i in range(5)]
    left, right = build(*variables)[k]
    return (left - right).d


def places(degrees):
    """The place of each variable in the packed integer, and the number of places."""
    strides = []
    m = 1
    for x in degrees:
        strides.append(m)
        m *= x + 1
    return strides, m


def digits(n, bits, count):
    """Yield (i, c_i) for the c_i != 0 with n = sum c_i 2^(bits i), |c_i| <= 2^(bits - 1)."""
    sign = -1 if n < 0 else 1
    size = bits//8
    data = abs(n).to_bytes(size*(count + 1), 'little')
    carry = 0
    for i in range(count + 1):
        c = int.from_bytes(data[i*size:(i + 1)*size], 'little') + carry
        carry = 0
        if c >= 1 << (bits - 1):
            c -= 1 << bits
            carry = 1
        if c:
            assert i < count
            yield i, sign*c
    assert carry == 0


def main():
    random.seed(1)
    bad = compare(2000)
    print('comparison with the definitions: %d failures at 2000 points' % bad)
    ok = bad == 0
    bits = 128
    modulus = (1 << 89) - 1
    for k, name in enumerate(NAMES):
        start = time.time()
        degrees = degree_bounds(k)
        strides, count = places(degrees)
        left, right = build(*[1 + (1 << (bits*q)) for q in strides])[k]
        point = [random.randrange(1, 1 << 30) for _ in range(5)]
        powers = [[pow(a, e, modulus) for e in range(x + 1)] for a, x in zip(point, degrees)]
        positive = negative = total = residue = 0
        for i, c in digits(left - right, bits, count):
            positive += c > 0
            negative += c < 0
            total += c
            for x, table in zip(degrees, powers):
                c = c*table[i % (x + 1)] % modulus
                i //= x + 1
            residue += c
        left, right = build(2, 2, 2, 2, 2)[k]
        test1 = total == left - right
        left, right = build(*[1 + a for a in point])[k]
        test2 = (residue - (left - right)) % modulus == 0
        ok &= negative == 0 and test1 and test2
        print('%s  positive %d  negative %d  value at 2 %s  value modulo a prime %s  %.0f s' % (
            name, positive, negative, 'agrees' if test1 else 'DIFFERS',
            'agrees' if test2 else 'DIFFERS', time.time() - start), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
