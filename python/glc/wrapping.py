"""Wrap a bare Hamiltonian before choosing a reference or expansion."""
from decimal import Decimal
from fractions import Fraction
from math import gcd, isfinite
from numbers import Integral

from .geometry import unit_cell, _add, _dot, _vec
from .hamiltonian import model, _exchange, _product, _tile_sites
from .model import _plain, _real
from .operators import _ordered


def _integer_pair(row):
    try:
        v = tuple(row)
    except TypeError as err:
        raise ValueError("expected two integer coordinates") from err
    if len(v) != 2 or any(isinstance(k, bool) or not isinstance(k, Integral) for k in v):
        raise ValueError("expected two integer coordinates")
    return tuple(map(int, v))


def _sum_tensor(a, b):
    # Do not concatenate rational strings, round Decimals or overflow NumPy ints.
    def add(x, y):
        x, y = _plain(x), _plain(y)
        if isinstance(x, float) or isinstance(y, float):
            return _real(float(Fraction(x)) + float(Fraction(y)))
        if isinstance(x, (str, Decimal)) or isinstance(y, (str, Decimal)):
            return Fraction(x) + Fraction(y)
        return x + y

    return tuple(tuple(add(x, y) for x, y in zip(u, v)) for u, v in zip(a, b))


class cylinder:
    """Identify one translation of a two-dimensional model, keeping the axis infinite.

    Pass independent integer rows axis and wrap in the original primitive basis.
    Use tube.model for any compatible expansion, tube.repeat for site data and
    tube.momentum for wavevectors. Build the interactions before wrapping.
    """
    def __init__(self, m, *, axis, wrap):
        if not isinstance(m, model) or m.cell.dimension != 2 or not m._spaces:
            raise ValueError("expected a populated two-dimensional glc.model")
        if tuple(m._spaces) != m.cell.sites:
            raise ValueError("cell changed outside the model")
        self.axis, self.wrap = _integer_pair(axis), _integer_pair(wrap)
        a, b = self.axis
        c, d = self.wrap
        self._det = a*d - b*c
        if not self._det:
            raise ValueError("axis and wrap must be independent")

        if abs(self._det)*len(m._spaces) > 2**31-1:
            raise ValueError("cylinder exceeds native site index range")
        # The x projections span g Z. At fixed x the shortest vertical
        # period has length |det|/g, from the combination (-c T + a C)/g.
        # Reduce this rectangle into the half-open (axis, wrap) cell.
        g = gcd(a, c)
        self.cells = tuple(sorted(self._reduce((x, y))[0] for x in range(g)
                                  for y in range(abs(self._det)//g)))
        self._sites = m.cell.sites
        self.labels = tuple((r, site.index) for r in self.cells for site in self._sites)

        def transform(v):
            x, y, z = v
            return ((x*d-y*c)/self._det, (a*y-b*x)/self._det, z)

        cell = unit_cell(m.cell.cartesian(self.axis), m.cell.cartesian(self.wrap),
                         m.cell.lattice[2], dimension=1, coordinates="fractional")
        self.model, self._table = _tile_sites(m, cell, ((*r, 0) for r in self.cells), transform)
        edges = {}
        terms = (*m._exchanges.values(), *m._products)
        for r in self.cells:
            for t in terms:
                start = self._table[t.bond.a, (*r, 0)]
                end, n = self.locate(t.bond.b, _add(r, t.bond.shift))
                if start == end and n == 0:
                    raise ValueError("interaction wraps onto the same site, enlarge the circumference")
                link = cell.bond(start, end, [n])
                if isinstance(t, _product):
                    self.model._products.append(_product(link, t.left, t.right, t.coefficient))
                    continue
                left, right, j = t.left, t.right, t.j
                # Canonicalize the constituent indices as well as the site indices.
                term = _exchange(link, left, right, j)
                if (start.index, left, end.index, right, link.shift) != term.key:
                    link, left, right, j = link.reversed(), right, left, tuple(zip(*j))
                if term.key in edges:
                    j = _sum_tensor(edges[term.key].j, j)
                edges[term.key] = _exchange(link, left, right, j)
        self.model._exchanges = {k: t for k, t in sorted(edges.items()) if any(map(any, t.j))}

        self.exchanges = tuple(self.model._exchanges.values())

    def _reduce(self, shift):
        # r = representative + n*axis + w*wrap. Only w is discarded.
        x, y = shift
        a, b = self.axis
        c, d = self.wrap
        n = (x*d-y*c) // self._det
        w = (a*y-b*x) // self._det
        return (x-n*a-w*c, y-n*b-w*d), n

    def locate(self, site, shift):
        """Return (cylinder site, integer axial shift) for an original site image."""
        r, n = self._reduce(_integer_pair(shift))
        try:
            return self._table[site, (*r, 0)], n
        except KeyError as err:
            raise ValueError("expected a site of the original model") from err

    def repeat(self, per_site):
        """Tile a sequence or site mapping in the order of the new model."""
        return _ordered(per_site, self._sites) * len(self.cells)

    def momentum(self, q, *, tol=1.e-10):
        """Convert original reciprocal coordinates, preserving transverse phases."""
        q = tuple(q)
        if len(q) not in (2, 3) or not isfinite(tol) or not 0 <= tol < .5:
            raise ValueError("expected two or three coordinates and 0 <= tol < 0.5")
        v = _vec(q)
        axial, transverse = _dot(v, self.axis), _dot(v, self.wrap)
        if not isfinite(axial) or not isfinite(transverse) or abs(transverse-round(transverse)) > tol:
            raise ValueError("momentum is incompatible with the circumference")
        return [axial, round(transverse), *v[2:len(q)]]
