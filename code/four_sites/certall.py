"""First program for the seven inequalities (E1) to (E7) on four sites.

For each inequality and each case the numerator is expanded as a polynomial in
t_1, ..., t_5 >= 0, where X_i = 1 + t_i, except that X_3 = 1 + t_3 + t_4 in the
case X_3 >= X_4 and X_4 = 1 + t_3 + t_4 in the case X_4 >= X_3. The program
counts the nonzero and the negative coefficients. It also compares the
expansion with a direct evaluation of the numerator at three random integer
points. This tests the polynomial arithmetic.
"""
import random
import sys
import time

from cert3 import num
from certdef import build
from poly import P

CASES = [
    ('E1', ['all']),
    ('E2', ['all']),
    ('E4', ['X3>=X4', 'X4>=X3']),
    ('E5', ['X3>=X4', 'X4>=X3']),
    ('E6', ['X3>=X4', 'X4>=X3']),
    ('E7', ['all']),
    ('E3', ['X3>=X4']),
]


def numerator(name, X):
    return num(*X) if name == 'E3' else build(*X)[name]()


def substitute(case, t):
    X = [q + 1 for q in t]
    if case == 'X3>=X4':
        X[2] = t[2] + t[3] + 1
    if case == 'X4>=X3':
        X[3] = t[3] + t[2] + 1
    return X


def main():
    random.seed(7)
    start = time.time()
    variables = [P.var(i) for i in range(5)]
    all_ok = True
    for name, cases in CASES:
        for case in cases:
            p = numerator(name, substitute(case, variables))
            same = True
            for _ in range(3):
                point = [random.randrange(0, 10**4) for _ in range(5)]
                same &= p.at(point) == numerator(name, substitute(case, point))
            negative, nonzero = p.count()
            ok = negative == 0 and nonzero > 0 and same
            all_ok &= ok
            print('%s  %-7s nonzero %6d  negative %d  evaluation %s  %.0f s' % (
                name, case, nonzero, negative, 'agrees' if same else 'DIFFERS',
                time.time() - start), flush=True)
    print('all coefficients are nonnegative' if all_ok else 'FAILED')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
