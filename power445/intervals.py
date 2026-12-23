"""Directed fixed-point intervals for the Circle26 tangent checks."""
from fractions import Fraction
from functools import lru_cache
from math import factorial, isqrt

S = 10**30


def point(x):
    if isinstance(x, Fixed):
        return x
    assert isinstance(x, int)
    return Fixed(x)


class Fixed:
    __slots__ = ("lo", "hi")

    def __init__(self, value):
        assert isinstance(value, int)
        self.lo = self.hi = value * S

    @classmethod
    def bounds(cls, lo, hi):
        assert isinstance(lo, int) and isinstance(hi, int) and lo <= hi
        a = cls.__new__(cls)
        a.lo, a.hi = lo, hi
        return a

    def upper(self):
        return Fixed.bounds(self.hi, self.hi)

    def __add__(self, y):
        y = point(y)
        return Fixed.bounds(self.lo + y.lo, self.hi + y.hi)

    __radd__ = __add__

    def __neg__(self):
        return Fixed.bounds(-self.hi, -self.lo)

    def __sub__(self, y):
        return self + (-point(y))

    def __rsub__(self, x):
        return point(x) + (-self)

    def __abs__(self):
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return -self
        return Fixed.bounds(0, max(-self.lo, self.hi))

    def __mul__(self, y):
        y = point(y)
        ends = (self.lo*y.lo, self.lo*y.hi, self.hi*y.lo, self.hi*y.hi)
        return Fixed.bounds(min(ends)//S, -(-max(ends)//S))

    __rmul__ = __mul__

    def __pow__(self, exponent):
        assert exponent == 2
        return self * self

    def __truediv__(self, y):
        if isinstance(y, int):
            assert y > 0
            return Fixed.bounds(self.lo//y, -(-self.hi//y))
        assert isinstance(y, Fixed) and y.lo > 0
        return self * Fixed.bounds(S*S//y.hi, -(-S*S//y.lo))

    def __rtruediv__(self, x):
        return point(x) / self

    def sqrt(self):
        assert self.lo >= 0
        return Fixed.bounds(isqrt(self.lo*S), isqrt(self.hi*S)+1)

    def __lt__(self, y):
        return self.hi < point(y).lo

    def __gt__(self, y):
        return self.lo > point(y).hi

    def __float__(self):
        return (self.lo+self.hi)/(2*S)

    def __repr__(self):
        return f"[{self.lo},{self.hi}]/10^30"

    @staticmethod
    def pi():
        return PI

    def sin_pi(self):
        return trig(self.lo, self.hi, 1)

    def tan_pi(self):
        return self.sin_pi() / trig(self.lo, self.hi, 0)


def atan_recip(n):
    def partial(count):
        return sum(Fraction((-1)**i, (2*i+1)*n**(2*i+1)) for i in range(count))
    return Fixed.bounds((S*partial(32))//1, -((-S*partial(33))//1))


PI = 16*atan_recip(5)-4*atan_recip(239)
assert 3 < PI < 4
# Taylor through degree 46 or 47. For |x| <= 2 the omitted
# remainder has magnitude at most 2^47/47! < 1/S.
assert S * 2**47 < factorial(47)
COEFF = tuple(Fixed((-1)**(n//2))/factorial(n) for n in range(48))


@lru_cache(1024)
def trig(lo, hi, odd):
    x = Fixed.bounds(lo, hi)*PI
    assert abs(x) < 2 and odd in (0, 1)
    square = x*x
    val = COEFF[46+odd]
    for n in range(44+odd, -1, -2):
        val = COEFF[n] + square*val
    return (x*val if odd else val) + Fixed.bounds(-1, 1)
