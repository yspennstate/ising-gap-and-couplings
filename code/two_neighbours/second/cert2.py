"""The expansions of cert.py after the common monomial factor is divided out.

The numbers of coefficients are those given in the paper.
"""
import math
import random
import sys
import time

from cert import NAMES, build, degree_bounds, digits, places


def monomial_factor(k):
    """The exponents of p, s, r, t, z in the largest monomial that divides left - right.

    One variable is a large prime and the others are random. The prime divides
    the value at least as often as the variable divides the polynomial. If it did
    so more often, the division in main() would leave a remainder.
    """
    prime = (1 << 61) - 1
    exponents = []
    for j in range(5):
        point = [random.randrange(2, 10**6) for _ in range(5)]
        point[j] = prime
        left, right = build(*point)[k]
        n = left - right
        e = 0
        while n % prime == 0:
            n //= prime
            e += 1
        exponents.append(e)
    return exponents


def main():
    bits = 64
    ok = True
    for k, name in enumerate(NAMES):
        start = time.time()
        factor = monomial_factor(k)
        degrees = [x - e for x, e in zip(degree_bounds(k), factor)]
        strides, count = places(degrees)
        point = [1 + (1 << (bits*q)) for q in strides]
        left, right = build(*point)[k]
        n = left - right
        del left, right
        for x, e in zip(point, factor):
            if e:
                n, remainder = divmod(n, x**e)
                assert remainder == 0
        positive = negative = total = content = 0
        for _, c in digits(n, bits, count):
            positive += c > 0
            negative += c < 0
            total += c
            content = math.gcd(content, c)
        left, right = build(2, 2, 2, 2, 2)[k]
        test = total*2**sum(factor) == left - right
        ok &= negative == 0 and test
        print('%s  factor p^%d s^%d r^%d t^%d z^%d' % ((name,) + tuple(factor)),
              ' positive %d  negative %d  common divisor %d  value at 2 %s  %.0f s' % (
                  positive, negative, content, 'agrees' if test else 'DIFFERS',
                  time.time() - start), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
