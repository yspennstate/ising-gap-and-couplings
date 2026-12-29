"""Polynomials in five variables with integer coefficients.

The coefficients are Python integers in a five-dimensional numpy array of
dtype object, indexed by the exponents. To multiply two polynomials, each is
packed into one long integer with a fixed number of bytes for every
coefficient, and the product of the two long integers is unpacked.
"""
import numpy as np


class P:
    __slots__ = ('a',)

    def __init__(self, a):
        self.a = a

    @staticmethod
    def var(i):
        shape = [1] * 5
        shape[i] = 2
        a = np.zeros(shape, object)
        index = [0] * 5
        index[i] = 1
        a[tuple(index)] = 1
        return P(a)

    @staticmethod
    def const(c):
        a = np.zeros([1] * 5, object)
        a[(0,) * 5] = int(c)
        return P(a)

    def __add__(self, other):
        if not isinstance(other, P):
            other = P.const(other)
        shape = [max(p, q) for p, q in zip(self.a.shape, other.a.shape)]
        return P(enlarge(self.a, shape) + enlarge(other.a, shape))

    __radd__ = __add__

    def __neg__(self):
        return P(-self.a)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if not isinstance(other, P):
            return P(self.a * int(other))
        shape = [p + q - 1 for p, q in zip(self.a.shape, other.a.shape)]
        # Every coefficient of the product is less than half in absolute value.
        bound = largest(self.a) * largest(other.a) * min(self.a.size, other.a.size)
        nbytes = (bound.bit_length() + 2 + 7) // 8
        size = int(np.prod(shape))
        half = 1 << (8 * nbytes - 1)
        # Adding half to every coefficient makes all of them positive.
        offset = int.from_bytes(half.to_bytes(nbytes, 'little') * size, 'little')
        product = pack(self.a, shape, nbytes) * pack(other.a, shape, nbytes)
        data = (product + offset).to_bytes(nbytes * size + 8, 'little')
        r = np.empty(size, object)
        for i in range(size):
            r[i] = int.from_bytes(data[i * nbytes:(i + 1) * nbytes], 'little') - half
        return P(r.reshape(shape))

    __rmul__ = __mul__

    def at(self, point):
        """The value at a list of five integers."""
        t = self.a
        for x in point:
            r = 0
            for j in range(t.shape[0] - 1, -1, -1):
                r = r * x + t[j]
            t = r
        return t

    def count(self):
        """The number of negative and the number of nonzero coefficients."""
        f = self.a.ravel()
        return sum(1 for c in f if c < 0), sum(1 for c in f if c != 0)


def enlarge(a, shape):
    b = np.zeros(shape, object)
    b[tuple(slice(0, n) for n in a.shape)] = a
    return b


def largest(a):
    return max(1, max(abs(c) for c in a.ravel()))


def pack(a, shape, nbytes):
    f = enlarge(a, [a.shape[0]] + shape[1:]).ravel()
    positive = b''.join((c if c > 0 else 0).to_bytes(nbytes, 'little') for c in f)
    negative = b''.join((-c if c < 0 else 0).to_bytes(nbytes, 'little') for c in f)
    return int.from_bytes(positive, 'little') - int.from_bytes(negative, 'little')
