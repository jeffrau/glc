"""Numerical transforms of labelled sequences. No cluster or model dependencies."""
from __future__ import annotations

import cmath
import math
from numbers import Complex, Real
import sys

from .model import _order


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Complex):
        raise TypeError("expected a real or complex number")
    x = float(x) if isinstance(x, Real) else complex(x)
    if not cmath.isfinite(x):
        raise ValueError("sequence and evaluation point must be finite")
    return x


def _values(xs):
    from . import ComplexSeries, ExactSeries, Series
    if isinstance(xs, ExactSeries):
        raise TypeError("use to_numeric() before numerical analysis")
    if isinstance(xs, (Series, ComplexSeries)):
        raise TypeError("use the series method with an explicit evaluation point")
    data = tuple(map(_number, xs))
    if not data:
        raise ValueError("empty sequence")
    return data


def _sum(xs):
    if any(isinstance(x, complex) for x in xs):
        return complex(math.fsum(x.real for x in xs), math.fsum(x.imag for x in xs))
    return math.fsum(xs)


def _prefix(terms):
    return tuple(_sum(terms[:i+1]) for i in range(len(terms)))


def _select(orders, parity):
    if parity is None:
        return tuple(range(len(orders)))
    if parity not in ("even", "odd"):
        raise ValueError("parity must be 'even', 'odd' or None")
    selected = tuple(i for i, n in enumerate(orders) if n % 2 == (parity == "odd"))
    if not selected:
        raise ValueError("empty subsequence")
    return selected


def _report(method, orders, parity, rows):
    rows.sort(key=lambda row: row["order"])
    return {"method": method, "parity": parity, "input_orders": orders,
            "transformed_orders": tuple(dict.fromkeys(row["order"] for row in rows)),
            "approximants": rows, "eligible_fits": sum(row["eligible"] for row in rows)}


def _row(value, inputs, reason=None, **info):
    row = dict(order=inputs[-1], input_orders=inputs, value=value,
               status="accepted" if reason is None else "rejected",
               eligible=reason is None, **info)
    if reason is not None:
        row["reason"] = reason
    return row


def _latest(report):
    row = report["approximants"][-1]
    if not row["eligible"]:
        raise ValueError(row["reason"])
    return row["value"]


def _wynn(sums, orders, cycles, parity):
    indices = _select(orders, parity)
    labels = tuple(orders[i] for i in indices)
    depth = (len(labels)-1)//2
    if cycles is not None:
        cycles = _order(cycles, "cycles")
        if cycles < 1 or cycles > depth:
            raise ValueError("Wynn requires positive cycles and at least 2*cycles+1 partial sums")
        depth = cycles
    # epsilon[-1] = 0, epsilon[0] = S. Odd columns are auxiliaries.
    # Propagate failures only through the cells which actually depend on them.
    previous = [(0., None, math.inf)] * len(labels)
    current = [(sums[i], None, math.inf) for i in indices]
    rows = []
    for k in range(1, 2*depth+1):
        following = []
        for i in range(len(current)-1):
            a, left, sa = current[i]
            b, right, sb = current[i+1]
            c, middle, sc = previous[i+1]
            reason = left or right or middle
            margin = min(sa, sb, sc)
            value = None
            if reason is None:
                delta = b-a
                scale = max(abs(a), abs(b))
                margin = min(margin, abs(delta)/scale if scale else 0.)
                if not cmath.isfinite(delta):
                    reason = f"nonfinite Wynn difference at column {k}, order {labels[i+k]}"
                elif margin <= 32*sys.float_info.epsilon:
                    reason = f"singular Wynn denominator at column {k}, order {labels[i+k]}"
                else:
                    value = c + 1/delta
                    if not cmath.isfinite(value):
                        value = None
                        reason = f"nonfinite Wynn result at column {k}, order {labels[i+k]}"
            following.append((value, reason, margin))
            if k % 2 == 0 and cycles in (None, k//2):
                rows.append(_row(value, labels[i:i+k+1], reason, cycles=k//2,
                                 min_relative_difference=margin))
        previous, current = current, following
    return _report("wynn", labels, parity, rows)


def _euler(terms, orders, start, parity):
    indices = _select(orders, parity)
    labels = tuple(orders[i] for i in indices)
    if start is not None:
        start = _order(start, "start")
        if start not in labels:
            raise ValueError("Euler start must be a retained order")
    # Collect all increments between successive selected partial sums.
    # The fixed prefix is added after the transform to avoid subtracting
    # nearly equal large partial sums in an alternating tail.
    groups = [_sum(terms[j+1:i+1]) for j, i in zip((-1,)+indices, indices)]
    rows = []
    for p, first in enumerate(labels):
        if start is not None and start != first:
            continue
        prefix = _sum(terms[:indices[p-1]+1]) if p else 0.
        # The sum of the first d Euler differences is the binomial
        # average of d+1 partial sums, beginning just before the tail.
        work = []
        transformed = []
        for i in range(p, len(groups)):
            x = groups[i]
            for j, old in enumerate(work):
                work[j], x = x, .5*old+.5*x
            work.append(x)
            transformed.append(.5*x)
            value = _sum([prefix, *transformed])
            rows.append(_row(value, labels[:i+1], start=first, terms=i-p+1))
    return _report("euler", labels, parity, rows)


def wynn_table(*, partial_sums, cycles=None, parity=None):
    """Tabulate Wynn epsilon estimates for consecutive partial sums starting at index zero.

    Use parity='even' or 'odd' to select a subsequence. Omitting cycles
    includes every feasible positive cycle count. Failed windows retain a reason.
    """
    sums = _values(partial_sums)
    return _wynn(sums, tuple(range(len(sums))), cycles, parity)


def wynn(*, partial_sums, cycles=1, parity=None):
    """Return the final Wynn estimate. A singular final window raises ValueError."""
    return _latest(wynn_table(partial_sums=partial_sums, cycles=_order(cycles, "cycles"),
                              parity=parity))


def euler_table(*, increments, start=None, parity=None):
    """Tabulate Euler tail averages. Omit start to compare all possible tail starts."""
    terms = _values(increments)
    return _euler(terms, tuple(range(len(terms))), start, parity)


def euler(*, increments, start, parity=None):
    """Sum the prefix and Euler-transform the tail from the given inclusive index."""
    return _latest(euler_table(increments=increments, start=_order(start, "start"),
                               parity=parity))


class _sequence_methods:
    def _terms(self, at):
        x = _number(at)
        return _values(c*x**i for i, c in enumerate(self.coefficients))

    def wynn(self, *, at, cycles=1, parity=None):
        """Transform partial sums at one evaluation point with glc.wynn."""
        return wynn(partial_sums=_prefix(self._terms(at)), cycles=cycles, parity=parity)

    def wynn_table(self, *, at, cycles=None, parity=None):
        """Compare Wynn windows and their smallest relative differences."""
        return dict(wynn_table(partial_sums=_prefix(self._terms(at)), cycles=cycles, parity=parity),
                    evaluation_point=at)

    def euler(self, *, at, start, parity=None):
        """Transform the tail of the evaluated series starting at power start."""
        return euler(increments=self._terms(at), start=start, parity=parity)

    def euler_table(self, *, at, start=None, parity=None):
        """Compare Euler estimates across starting and final powers."""
        return dict(euler_table(increments=self._terms(at), start=start, parity=parity),
                    evaluation_point=at)
