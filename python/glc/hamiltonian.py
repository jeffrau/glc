"""Hamiltonians on a translation cell. No choice of reference is made here."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from itertools import product as cartesian_product

from .geometry import unit_cell, _site, _bond, _handle, _add, _neg, _shift
from .model import Block, _spin, _tensor
from ._classical import _classical_spin, _check_polynomial, _vector


@dataclass
class _space:
    data: dict


def spin_site(spin, *, g=None, onsite=None, field=None):
    """A physical spin with scalar or tensor g in the ambient spin coordinates."""
    if isinstance(spin, _classical_spin):
        return _space(spin.site(g, onsite, field))
    return _space(_spin(spin, kind="spin", g=g, onsite=onsite, field=field))


def local_space(h0, operators, *, v=None, offsets=None, physical_spins=None):
    """Finite matrix space in the supplied basis, with optional weak onsite term."""
    if not isinstance(operators, Mapping) or any(not isinstance(k, str) or not k for k in operators):
        raise ValueError("operators must be named matrices")
    n = len(h0)
    for matrix in (h0, *operators.values(), *((v,) if v is not None else ())):
        if n < 2 or len(matrix) != n or any(len(row) != n for row in matrix):
            raise ValueError("local matrices must be square with the same dimension")
    if offsets is not None and set(offsets).difference(operators):
        raise ValueError("unknown operator in offsets")
    data = dict(kind="local", h0=h0, operators=dict(operators))
    data.update({k: x for k, x in dict(v=v, offsets=offsets,
                 physical_spins=physical_spins).items() if x is not None})
    return _space(deepcopy(data))


class block(Block):
    """A reusable template of spins with internal exchanges."""
    def add_exchange(self, left, right, j, *, part="h0"):
        """Add one internal tensor to part='h0' or part='v' on a spin pair.

        Each part accepts the pair once. The physical coupling is their sum.
        """
        if part not in ("h0", "v"):
            raise ValueError("part must be h0 or v")
        name = "internal_bonds" if part == "h0" else "weak_bonds"
        if any({t["a"], t["b"]} == {left.index, right.index} for t in self._data[name]):
            raise ValueError(f"duplicate internal exchange in part={part!r}")
        super().add_exchange(left, right, _tensor(j), part=part.upper())


@dataclass(frozen=True)
class _atom(_handle):
    site: _site
    index: int


@dataclass(frozen=True)
class _placement(_handle):
    site: _site
    template: Block
    count: int

    def __getitem__(self, atom):
        if atom.owner is not self.template or not 0 <= atom.index < self.count:
            raise ValueError("foreign block constituent")
        return _atom(self.site, atom.index)


@dataclass(frozen=True, eq=False)
class _exchange(_handle):
    bond: _bond
    left: int
    right: int
    j: tuple

    @property
    def key(self):
        i, k, d = self.bond.a.index, self.bond.b.index, self.bond.shift
        return min((i, self.left, k, self.right, d), (k, self.right, i, self.left, _neg(d)))


@dataclass(frozen=True)
class _product(_handle):
    bond: _bond
    left: str
    right: str
    coefficient: object


def _selection(x, cls=_bond):
    seq = (x,) if isinstance(x, cls) else tuple(x)
    if not seq or not all(isinstance(t, cls) for t in seq):
        raise ValueError("expected a nonempty selection of matching handles")
    return seq


def _placed(spec, cell):
    if isinstance(spec, _classical_spin):
        return spec.site()
    if isinstance(spec, Block):
        data = deepcopy(spec._data)
        if not data["spins"]:
            raise ValueError("empty block")
        for atom in data["spins"]:
            atom["position"] = cell.fractional(atom.get("position", [0]))
        return data
    if not isinstance(spec, _space):
        raise TypeError("expected spin_site, local_space or block")
    data = deepcopy(spec.data)
    if "offsets" in data:
        data["offsets"] = {k: cell.fractional(v) for k, v in data["offsets"].items()}
    return data


class model:
    """Build a Hamiltonian on a populated cell, or place sites incrementally."""
    def __init__(self, cell=None, *, spin=None, sites=None, field=None, mu_b=1, name="model"):
        self.cell = unit_cell([1]) if cell is None else cell
        self.name = name
        self.field = deepcopy(field)
        self.mu_b = mu_b
        self._spaces = {}
        self._exchanges = {}
        self._products = []
        self._incremental = not self.cell.sites
        if self._incremental:
            if sites is not None or spin is not None:
                raise ValueError("populate the cell first or add sites to the empty model")
            return
        if (spin is None) == (sites is None):
            raise ValueError("choose exactly one of spin or sites")
        if spin is not None:
            sites = ({a: spin_site(s) for a, s in spin.items()} if isinstance(spin, Mapping)
                     else {a: spin_site(spin) for a in self.cell.sites})
        if not isinstance(sites, Mapping) or set(sites) != set(self.cell.sites):
            raise ValueError("provide a local space for each site of this cell exactly once")
        self._spaces = {a: _placed(sites[a], self.cell) for a in self.cell.sites}
        for s in self._spaces.values():
            self._check_space(s)

    @classmethod
    def from_swim(cls, model, *, spin):
        """Copy a Swim bilinear Hamiltonian with uniform physical spin S.

        Sum repeated directed terms and check transposed reverses before
        taking their half-sum. Copy moment frames as g and laboratory field
        energies as site fields with mu_b=1. Order and scattering metadata
        stay in Swim. Single-ion terms are unsupported.
        """
        from ._spin_interchange import from_swim
        return from_swim(cls, model, spin)

    def spin_model_data(self):
        """Return independent binary64 data for a uniform bilinear spin model.

        vectors and sites are Cartesian rows. frames are the g matrices and
        fields include mu_b, before applying the frames. spin is physical S.
        exchanges lists (i, j, shift, J) once per physical bond, zero-based.
        Exact coefficients can round. Unsupported terms raise ValueError.
        """
        from ._spin_interchange import spin_model_data
        return spin_model_data(self)

    def _check_space(self, data):
        if self._spaces:
            first = next(iter(self._spaces.values()))
            if first.get("ambient") != data.get("ambient"):
                raise ValueError("use only classical sites with a common ambient dimension")

    def add_site(self, spec, position=(0,)):
        """Place a spin, matrix space or block template. For a block use placement[constituent]."""
        if not self._incremental or len(self.cell.sites) != len(self._spaces):
            raise ValueError("site list fixed or cell changed outside the model")
        data = _placed(spec, self.cell)
        self._check_space(data)
        a = self.cell.add_site(position)
        self._spaces[a] = data
        return _placement(a, spec, len(data["spins"])) if isinstance(spec, Block) else a

    def add_spin(self, spin, position=(0,), *, g=None, onsite=None, field=None):
        """Place a physical spin S and return its site handle. Use 0.5 for spin half."""
        return self.add_site(spin_site(spin, g=g, onsite=onsite, field=field), position)

    def add_local(self, h0, operators, position=(0,), *, v=None, offsets=None, physical_spins=None):
        """Place a finite matrix space and return its site handle. See glc.local_space."""
        return self.add_site(local_space(h0, operators, v=v, offsets=offsets,
                                         physical_spins=physical_spins), position)

    def _check(self, a):
        if a not in self._spaces:
            raise ValueError("site does not belong to this model")
        return self._spaces[a]

    def _physical(self, a):
        s = self._check(a)
        if s["kind"] not in ("spin", "classical"):
            raise ValueError("expected a physical spin")
        return s

    def set_g(self, a, g):
        """Set the magnetic g tensor. A scalar means g times the identity."""
        site = self._physical(a)
        site["g"] = _tensor(g, site.get("ambient", 3))

    def set_field(self, a, field):
        """Override the model field on this spin in the physical Zeeman term."""
        site = self._physical(a)
        site["field"] = (_vector(field, site["ambient"]) if "ambient" in site else deepcopy(field))

    def set_onsite(self, a, h):
        """Set a spin polynomial or, for a quantum spin, a matrix in descending m_z order."""
        site = self._physical(a)
        if "ambient" in site:
            _check_polynomial(h, site["ambient"])
        site["onsite"] = deepcopy(h)

    def get_onsite(self, a):
        """Return the original polynomial, a copy of the matrix or None, excluding fields."""
        if isinstance(a, _atom):
            site, index = self._endpoint(a)
            data = self._check(site)["spins"][index]
        else:
            data = self._physical(a)
        return deepcopy(data.get("onsite"))

    def _endpoint(self, a):
        if isinstance(a, _atom):
            if not 0 <= a.index < len(self._check(a.site).get("spins", [])):
                raise ValueError("invalid block constituent")
            return a.site, a.index
        self._physical(a)
        return a, 0

    def add_exchange(self, *args, j=None):
        """Add exchange and return one term handle or a tuple for a collection.

        Call add_exchange(bond, j), add_exchange(bonds, j) or
        add_exchange(a, b, shift, j). Pass j positionally or by keyword.
        A scalar gives j times the identity. Transpose a tensor when
        reversing the link. Keep handles for bond_energy and strong.
        """
        if j is None and len(args) in (2, 4):
            args, j = args[:-1], args[-1]
        if len(args) == 3:
            a, l = self._endpoint(args[0])
            b, r = self._endpoint(args[1])
            selection = self.cell.bond(a, b, args[2])
        elif len(args) == 1:
            selection, l, r = args[0], 0, 0
        else:
            raise TypeError("expected (bond or bonds, j) or (a, b, shift, j)")
        tensor = _tensor(j, next(iter(self._spaces.values()), {}).get("ambient", 3))
        pending = {}
        for link in _selection(selection):
            if len(args) == 1:
                self._physical(link.a)
                self._physical(link.b)
            t = _exchange(link, l, r, tensor)
            if t.key in pending or t.key in self._exchanges:
                raise ValueError("duplicate or reversed physical exchange")
            pending[t.key] = t
        self._exchanges.update(pending)
        return next(iter(pending.values())) if isinstance(selection, _bond) else tuple(pending.values())

    def _operator(self, a, name):
        space = self._check(a)
        if space["kind"] in ("spin", "classical") and space.get("ambient", 3) == 3 and name in ("sx", "sy", "sz"):
            return
        if name not in space.get("operators", {}):
            raise ValueError(f"unknown operator {name!r} at site {a.index}")

    def add_product(self, *args, coefficient=None):
        """Add named operator products in place and return None.

        Call add_product(bonds, left, right, coefficient=1) for one
        bond or a collection, or add_product(a, left, b, right, shift,
        coefficient=1). The coefficient can also be positional. Include
        the adjoint term when needed for a Hermitian Hamiltonian.
        """
        if coefficient is None and len(args) in (4, 6):
            args, coefficient = args[:-1], args[-1]
        if coefficient is None:
            coefficient = 1
        if len(args) == 5:
            a, left, b, right, d = args
            links = (_bond(a, b, _shift(d, self.cell.dimension)),)
        elif len(args) == 3:
            links, left, right = args
            links = _selection(links)
        else:
            raise TypeError("expected (bonds, left, right) or (a, left, b, right, shift)")
        for link in links:
            self._operator(link.a, left)
            self._operator(link.b, right)
        self._products.extend(_product(link, left, right, coefficient) for link in links)

    def _snapshot(self):
        # Handles are immutable identities. Copy all user-owned mutable data.
        return deepcopy(self, {id(self.cell): self.cell})


def _tile_sites(m, cell, cells, transform):
    """Change basis for both site origins and offsets inside a local space."""
    table, sites = {}, {}
    for d in cells:
        for a, data in m._spaces.items():
            copy = deepcopy(data)
            for atom in copy.get("spins", []):
                atom["position"] = transform(atom["position"])
            if "offsets" in copy:
                copy["offsets"] = {k: transform(v) for k, v in copy["offsets"].items()}
            site = cell.add_site(transform(_add(a.position, d)), label=a.label)
            table[a, d] = site
            sites[site] = _space(copy)
    return model(cell, sites=sites, field=m.field, mu_b=m.mu_b, name=m.name), table


def supercell(m, repeats):
    """Repeat the physical cell along periodic axes and return (model, image)."""
    counts = _shift(repeats, m.cell.dimension)
    if len(repeats) != m.cell.dimension or any(x <= 0 for x in counts[:m.cell.dimension]):
        raise ValueError("expected one positive repeat count per periodic axis")
    counts = tuple(x or 1 for x in counts)
    rows = [tuple(k*t for t in row) for row, k in zip(m.cell.lattice, counts)]
    cell = unit_cell(*rows, dimension=m.cell.dimension, coordinates="fractional")

    def scaled(v):
        return tuple(x/k for x, k in zip(v, counts))

    copies = cartesian_product(*(range(k) for k in counts))
    out, table = _tile_sites(m, cell, copies, scaled)
    for (a, d), start in table.items():
        for t in (*m._exchanges.values(), *m._products):
            if t.bond.a != a:
                continue
            image = _add(t.bond.shift, d)
            delta, end = zip(*(divmod(x, k) for x, k in zip(image, counts)))
            link = _bond(start, table[t.bond.b, end], delta)
            if isinstance(t, _exchange):
                term = _exchange(link, t.left, t.right, t.j)
                out._exchanges[term.key] = term
            else:
                out._products.append(_product(link, t.left, t.right, t.coefficient))

    def image_of(site, shift):
        return table[site, _shift(shift, cell.dimension)]
    return out, image_of
