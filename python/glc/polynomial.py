"""Real spin polynomials and their fully symmetrized quantum operators."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import comb, isfinite, isqrt, prod, sqrt
from numbers import Integral, Real


def _scalar(x):
    if isinstance(x, bool) or not isinstance(x, (Real, Decimal)):
        raise TypeError("expected a real scalar")
    if isinstance(x, Integral):
        return int(x)
    if isinstance(x, Fraction):
        return x
    if isinstance(x, Decimal):
        if not x.is_finite():
            raise ValueError("expected a finite scalar")
        return Fraction(x)
    x = float(x)
    if not isfinite(x):
        raise ValueError("expected a finite scalar")
    return x


def _make(n, terms):
    return _polynomial(n, tuple(sorted((p, _scalar(c)) for p, c in terms.items() if c)))


@dataclass(frozen=True)
class _polynomial:
    """An immutable polynomial in commuting real components of one spin."""
    dimension: int
    _items: tuple

    @property
    def terms(self):
        """Return a copy of the nonzero coefficients keyed by exponent tuples."""
        return dict(self._items)

    def _coerce(self, other):
        if isinstance(other, _polynomial):
            if self.dimension != other.dimension:
                raise ValueError("spin polynomials must have the same dimension")
            return other
        return _make(self.dimension, {(0,) * self.dimension: _scalar(other)})

    def __pos__(self):
        return self

    def __neg__(self):
        return _polynomial(self.dimension, tuple((p, -c) for p, c in self._items))

    def __add__(self, other):
        out = self.terms
        for p, c in self._coerce(other)._items:
            out[p] = out.get(p, 0) + c
        return _make(self.dimension, out)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-self._coerce(other))

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        rhs = self._coerce(other)
        out = {}
        for p, c in self._items:
            for q, d in rhs._items:
                key = tuple(i + j for i, j in zip(p, q))
                out[key] = out.get(key, 0) + c*d
        return _make(self.dimension, out)

    __rmul__ = __mul__

    def __truediv__(self, divisor):
        divisor = _scalar(divisor)
        if not divisor:
            raise ZeroDivisionError("division by zero")
        if isinstance(divisor, int):
            divisor = Fraction(divisor)
        return _make(self.dimension, {p: c / divisor for p, c in self._items})

    def __pow__(self, power):
        if isinstance(power, bool) or not isinstance(power, Integral) or power < 0:
            raise ValueError("power must be a nonnegative integer")
        factor, power = self, int(power)
        result = self._coerce(1)
        while power:
            if power & 1:
                result *= factor
            power >>= 1
            if power:
                factor *= factor
        return result

    def evaluate(self, vector):
        """Evaluate on real components in the supplied axes, without normalizing."""
        values = tuple(map(_scalar, vector))
        if len(values) != self.dimension:
            raise ValueError(f"expected {self.dimension} spin components")
        return sum(c * prod(x**i for x, i in zip(values, p)) for p, c in self._items)

    __call__ = evaluate

    def matrix(self, *, spin):
        """Fully symmetrize each monomial for spin S in descending m_z order."""
        return self._matrix(spin, request=False)

    def _matrix(self, spin, *, request):
        from .model import _twice_spin
        if self.dimension != 3:
            raise ValueError("quantum spin matrices require three components (x, y, z)")
        n = _twice_spin(spin)
        if n > 100:
            raise ValueError("spin above 50 requires compact site levels without onsite matrices")
        return _quantize(self.terms, n, request)


def spin_components(n=3):
    """Return n symbolic components of one spin, by default (sx, sy, sz).

    Use real scalars, +, -, *, division by a scalar and nonnegative integer
    powers. Products commute until the entire monomial is symmetrized by
    .matrix(spin=S) or when used as an onsite term on a physical spin.
    Call the expression on a real vector to evaluate the original polynomial.
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("number of spin components must be a positive integer")
    n = int(n)
    return tuple(_make(n, {(0,)*i + (1,) + (0,)*(n-i-1): 1}) for i in range(n))


def _parents(p):
    for axis, count in enumerate(p):
        if count:
            yield axis, p[:axis] + (count-1,) + p[axis+1:]


def _word_sum(n, p, previous):
    """Sum distinct words by their first letter, using integer matrices.

    In the basis scaled by D[j] = sqrt(binomial(2S, j)), D^-1 S+ D has
    superdiagonal n-j and D^-1 S- D has subdiagonal j (n = 2S).
    Strip 1/2 per letter and i per y. This makes each multiplication
    tridiagonal and keeps cancellations exact before the final conversion.
    """
    out = {}
    for axis, parent in _parents(p):
        for (i, j), v in previous[parent].items():
            if axis == 2:
                out[i, j] = out.get((i, j), 0) + (n-2*i)*v
            else:
                if i:
                    index = i-1, j
                    out[index] = out.get(index, 0) + (n-i+1)*v * (-1 if axis == 1 else 1)
                if i < n:
                    index = i+1, j
                    out[index] = out.get(index, 0) + (i+1)*v
    return {key: v for key, v in out.items() if v}


def _integer_entry(a, wi, wj):
    """Return a*sqrt(wi/wj) as an integer only if its square proves it."""
    if wi == wj:
        return a.numerator if a.denominator == 1 else None
    square, remainder = divmod(a.numerator**2 * wi, a.denominator**2 * wj)
    if not remainder:
        root = isqrt(square)
        if root*root == square:
            return -root if a < 0 else root
    return None


def _quantize(terms, n, request):
    # A deliberate float must survive even if it has an integer value.
    exact = all(not isinstance(c, float) for c in terms.values())
    # Only retain matrices for adjacent degrees. Each distinct ordering
    # occurs once, so divide by the multinomial, not the full factorial.
    degree = max(map(sum, terms), default=0)
    needed = [set() for _ in range(degree+1)]
    for p in terms:
        needed[sum(p)].add(p)
    for d in range(degree, 0, -1):
        for p in needed[d]:
            needed[d-1].update(parent for _, parent in _parents(p))

    real, imag = {}, {}
    previous = {}
    for d, powers in enumerate(needed):
        current = {}
        for p in powers:
            words = _word_sum(n, p, previous) if d else {(i, i): 1 for i in range(n+1)}
            current[p] = words
            if p not in terms:
                continue
            x, y, z = p
            count = comb(d, x) * comb(y+z, y)
            scale = Fraction(terms[p]) * (-1)**(y//2) / (count << d)
            part = imag if y % 2 else real
            for key, v in words.items():
                if key[0] <= key[1]:
                    part[key] = part.get(key, 0) + scale*v
        previous = current

    weights = [comb(n, i) for i in range(n+1)]
    result = [[0]*(n+1) for _ in range(n+1)]
    for i, j in real.keys() | imag.keys():
        a, b = real.get((i, j), 0), imag.get((i, j), 0)
        value = _integer_entry(a, weights[i], weights[j]) if exact and not b else None
        if value is None and exact and not b and request and n == 1:
            # Keep nonintegral entries exact for the rational spin-half backend.
            value = a
        if value is None:
            scale = sqrt(weights[i] / weights[j])
            value = complex(a, b)*scale if b else float(a)*scale
        result[i][j] = value
        result[j][i] = value.conjugate()
    return result
