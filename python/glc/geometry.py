"""Periodic geometry shared by physical spins and arbitrary local spaces."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, tau
from numbers import Integral

from . import _native


def _vec(x):
    v = tuple(float(t) for t in x)
    if not 1 <= len(v) <= 3 or not all(map(isfinite, v)):
        raise ValueError("expected one to three finite coordinates")
    return v + (0.,) * (3 - len(v))


def _shift(v, dim):
    v = tuple(v)
    if (not 1 <= len(v) <= 3 or any(v[dim:]) or
            any(isinstance(t, bool) or not isinstance(t, Integral) or
                abs(t) > 2**31-1 for t in v)):
        raise ValueError("expected integer shifts along periodic axes")
    return tuple(map(int, v)) + (0,) * (3-len(v))


def _dot(a, b):
    return sum(i*j for i, j in zip(a, b))


def _cross(a, b):
    x, y, z = a
    u, v, w = b
    return y*w-z*v, z*u-x*w, x*v-y*u


def _unit(x):
    n = hypot(*x)
    if not n:
        raise ValueError("dependent primitive vectors")
    return tuple(t/n for t in x)


def _add(a, b):
    return tuple(x+y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _neg(v):
    return tuple(-x for x in v)


class _handle:
    def __deepcopy__(self, memo):
        return self


@dataclass(frozen=True)
class _site(_handle):
    owner: object
    index: int
    position: tuple
    label: object = None

    def at(self, shift):
        """Select this physical spin in a translated cell when defining blocks."""
        return _image(self, _shift(shift, self.owner.dimension))


@dataclass(frozen=True)
class _image(_handle):
    site: _site
    shift: tuple


@dataclass(frozen=True)
class _bond(_handle):
    a: _site
    b: _site
    shift: tuple

    @property
    def vector(self):
        """Cartesian displacement from a to the translated b."""
        return self.a.owner.cartesian(_add(_sub(self.b.position, self.a.position), self.shift))

    @property
    def length(self):
        """Euclidean length of the bond in the units of the lattice vectors."""
        return hypot(*self.vector)

    def reversed(self):
        """Exchange endpoints and negate the shift. Transpose the coupling when reversing a link."""
        return _bond(self.b, self.a, _neg(self.shift))

    @property
    def key(self):
        """Orientation-independent site and translation key for this cell."""
        return min((self.a.index, self.b.index, self.shift),
                   (self.b.index, self.a.index, _neg(self.shift)))


class unit_cell:
    """One to three primitive row vectors. Positions default to Cartesian."""
    def __init__(self, *vectors, dimension=None, coordinates="cartesian"):
        dim = len(vectors) if dimension is None else dimension
        if type(dim) is not int or not 1 <= dim <= len(vectors) <= 3:
            raise ValueError("expected one to three vectors and valid periodic dimension")
        if coordinates not in ("cartesian", "fractional"):
            raise ValueError("coordinates must be cartesian or fractional")
        rows = list(map(_vec, vectors))
        if len(rows) == 1:
            u = _unit(rows[0])
            k = min(range(3), key=lambda i: abs(u[i]))
            rows.append(_unit(tuple((i == k)-u[k]*u[i] for i in range(3))))
        if len(rows) == 2:
            rows.append(_unit(_cross(*rows)))
        a, b, c = rows
        det = _dot(a, _cross(b, c))
        if not isfinite(det) or abs(det) <= 1.e-14*hypot(*a)*hypot(*b)*hypot(*c):
            raise ValueError("singular translation cell")
        self.dimension = dim
        self.coordinates = coordinates
        self.lattice = tuple(rows)
        self._dual = tuple(tuple(t/det for t in v) for v in
                           (_cross(b, c), _cross(c, a), _cross(a, b)))
        self._sites = []

    @property
    def sites(self):
        """Basis site handles in insertion order, as a tuple."""
        return tuple(self._sites)

    def fractional(self, position):
        """Convert from this cell's input convention to primitive coordinates."""
        v = _vec(position)
        return v if self.coordinates == "fractional" else tuple(_dot(v, t) for t in self._dual)

    def cartesian(self, fractional):
        """Convert fractional coordinates to a Cartesian three-vector."""
        return tuple(_dot(fractional, col) for col in zip(*self.lattice))

    def reciprocal_vector(self, momentum):
        """Cartesian wave vector, including 2 pi, for reciprocal lattice coordinates."""
        q = _vec(momentum)
        return tuple(tau*_dot(q, col) for col in zip(*self._dual))

    def add_site(self, position, *, label=None):
        """Place a basis site without wrapping its coordinates."""
        hash(label)
        a = _site(self, len(self._sites), self.fractional(position), label)
        self._sites.append(a)
        return a

    def bond(self, a, b, shift):
        """Return an oriented link from a to the image of b at integer cell shift."""
        if any(not isinstance(s, _site) or s.owner is not self for s in (a, b)):
            raise ValueError("bond endpoints must belong to this cell")
        d = _shift(shift, self.dimension)
        if a == b and not any(d):
            raise ValueError("use an onsite term for a zero-shift self interaction")
        return _bond(a, b, d)

    def neighbours(self, shell=1, *, tolerance=1.e-8):
        """Return one bond per physical link in the requested distance shell."""
        return neighbours(self, shell, tolerance=tolerance)


def neighbours(cell, shell=1, *, tolerance=1.e-8):
    """One representative per undirected link, ordered by endpoint indices and shift."""
    if (not isinstance(cell, unit_cell) or not cell.sites or type(shell) is not int
            or shell < 1 or not isfinite(tolerance) or tolerance <= 0):
        raise ValueError("expected a populated cell, positive shell index and distance tolerance")
    radius = min(hypot(*r) for r in cell.lattice[:cell.dimension])
    if tolerance >= radius/2:
        raise ValueError("distance tolerance too large for this lattice")
    sites = cell.sites
    links = _native.neighbours(cell.lattice[:cell.dimension],
                               [cell.cartesian(a.position) for a in sites], shell, tolerance)
    return tuple(cell.bond(sites[i], sites[j], shift) for i, j, shift in links)


@dataclass(frozen=True)
class _orbit:
    representative: _bond
    length: float
    members: tuple


def neighbour_classes(cell, shell=1, *, tolerance=1.e-8, symmetry_tolerance=1.e-6):
    """Spatial orbits of a distance shell, before any Hamiltonian restrictions."""
    bonds = neighbours(cell, shell, tolerance=tolerance)
    labels = {}
    ops = _native.spatial_operations(cell.dimension, cell.lattice,
        [a.position for a in cell.sites],
        [labels.setdefault(a.label, len(labels)+1) for a in cell.sites], symmetry_tolerance)
    parent = {b.key: b.key for b in bonds}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for rotation, mapping, shifts in ops:
        seen = set()
        for b in bonds:
            i, j = b.a.index, b.b.index
            shift = _add(tuple(_dot(row, b.shift) for row in rotation), _sub(shifts[j], shifts[i]))
            key = cell.bond(cell.sites[mapping[i]], cell.sites[mapping[j]], shift).key
            if key not in parent or key in seen:
                raise ValueError("spatial mapping does not permute the selected shell")
            seen.add(key)
            x, y = root(b.key), root(key)
            parent[max(x, y)] = min(x, y)
    groups = {}
    for b in bonds:
        groups.setdefault(root(b.key), []).append(b)
    return tuple(_orbit(g[0], g[0].length, tuple(g)) for g in groups.values())
