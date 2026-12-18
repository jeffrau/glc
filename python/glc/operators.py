"""Lower a snapshot and its periodic covering to the existing native schemas."""
from __future__ import annotations

from collections.abc import Mapping, Set
from copy import deepcopy
from dataclasses import dataclass
from math import prod

from .geometry import _image, _add, _sub, _vec, _dot
from .hamiltonian import _atom, _exchange, _selection
from .model import _onsite_matrix, _plain, _real, _tensor, _twice_spin


@dataclass(frozen=True)
class _probe:
    kind: str
    args: tuple


def _projection(kind, direction, weights, site):
    if isinstance(direction, str):
        if direction not in ("x", "y", "z"):
            raise ValueError("expected 'x', 'y', 'z' or a direction vector")
        direction = tuple(int(axis == direction) for axis in "xyz")
    if site is not None and weights is not None:
        raise ValueError("choose either site or weights")
    return _probe(kind, (direction, weights, site))


def spin(direction, *, weights=None, site=None):
    """Project spin along 'x', 'y', 'z' or an unnormalized vector.

    By default sum all spins. Select one physical site or placed block
    constituent with site=a, or give weights for every spin in the cell.
    """
    return _projection("spin", direction, weights, site)


def moment(direction, *, weights=None, site=None):
    """Project mu_b g S along a Cartesian axis or vector. Select sites as in spin()."""
    return _projection("moment", direction, weights, site)


def _cartesian(probe, weights, prefix, site):
    if not isinstance(prefix, str):
        raise TypeError("expected a string prefix")
    return {prefix + axis: probe(axis, weights=weights, site=site) for axis in "xyz"}


def cartesian_spins(*, weights=None, prefix="S", site=None):
    """Three named spin projections, optionally restricted to one physical spin."""
    return _cartesian(spin, weights, prefix, site)


def cartesian_moments(*, weights=None, prefix="M", site=None):
    """Three named moment projections with local g and mu_b, optionally on one spin."""
    return _cartesian(moment, weights, prefix, site)


def onsite(matrices):
    """One Hermitian matrix per original vertex, or a polynomial on a physical spin."""
    return _probe("onsite", (matrices,))


def operator(site, name, coefficient=1):
    """Translation sum of a named operator on one site."""
    return _probe("operator", (site, name, coefficient))


def product(bond, left, right, coefficient=1):
    """Translation sum of a named operator product on an oriented link."""
    return _probe("product", (bond, left, right, coefficient))


def components(terms):
    """Sum of local operator and product insertions."""
    return _probe("components", (tuple(terms),))


def bond_operator(bonds, tensor=None, *, tensors=None):
    """Sum spin bilinears in the supplied bond orientations, independent of J.

    Give one shared tensor or an ordered iterable of tensors, one per bond.
    Each entry is a real square matrix or a scalar times the identity.
    A reversed bond transposes its tensor when converted to model order.
    """
    if (tensor is None) == (tensors is None):
        raise ValueError("supply exactly one of tensor or tensors")
    if tensors is not None and (isinstance(bonds, (Mapping, Set)) or
                                isinstance(tensors, (Mapping, Set, str, bytes))):
        raise ValueError("per-bond tensors require ordered bonds and tensors")
    links = _selection(bonds)
    if tensors is None:
        matrices = (_tensor(tensor, None),) * len(links)
    else:
        try:
            entries = tuple(tensors)
        except TypeError as err:
            raise ValueError("expected one tensor per bond") from err
        if len(entries) != len(links):
            raise ValueError(f"expected one tensor per bond, got {len(entries)} for {len(links)} bonds")
        matrices = tuple(_tensor(t, None) for t in entries)
    return _probe("bond", (links, matrices))


def bond_energy(terms):
    """Measure exchange terms including their couplings."""
    return _probe("energy", (_selection(terms, _exchange),))


def _bond_tensors(m, op):
    if op.kind == "energy":
        for term in op.args[0]:
            if m._exchanges.get(term.key) is not term:
                raise ValueError("foreign exchange handle")
            yield term, term.j
    else:
        links, tensors = op.args
        for link, tensor in zip(links, tensors, strict=True):
            space = m._physical(link.a)
            m._physical(link.b)
            tensor = _tensor(tensor, space.get("ambient", 3))
            key = _exchange(link, 0, 0, tensor).key
            if key not in m._exchanges:
                raise ValueError("bond operator requires an exchange on this support")
            term = m._exchanges[key]
            yield term, tensor if link == term.bond else tuple(zip(*tensor))


def _dimension(data):
    if data["kind"] == "local":
        return len(data["h0"])
    return prod(_twice_spin(s["spin"])+1 for s in data.get("spins", [data]))


def _ordered(values, sites, site=None):
    if site is not None:
        if site not in sites:
            raise ValueError("site must be a physical spin of this model")
        return [int(a == site) for a in sites]
    if isinstance(values, Mapping):
        if set(values) != set(sites):
            raise ValueError("site mapping must cover the original sites exactly")
        return [values[a] for a in sites]
    seq = list(values)
    if len(seq) != len(sites):
        raise ValueError(f"expected {len(sites)} entries, one per site")
    return seq


def _split_exchange(physical, reference):
    # Subtract in the numerical local backend's input precision. Normalize
    # NumPy scalars before arithmetic and never threshold small remainders.
    def numeric(x):
        x = _plain(x)
        if isinstance(x, str):
            raise ValueError("reference_exchanges requires numerical exchange entries")
        return x if isinstance(x, int) else _real(float(x))

    j0 = tuple(tuple(numeric(x) for x in row) for row in _tensor(reference))
    weak = tuple(tuple(_real(numeric(x) - y) for x, y in zip(row, row0))
                 for row, row0 in zip(physical, j0))
    return j0, weak


class _layout:
    """Physical site i at image s_i belongs to block B_i at translation zero."""
    def __init__(self, m, local, blocks, strong, origins, reference_exchanges=None):
        self.m = m
        self.local = local
        self.sites = []
        self.location = {}
        self.terms = list(m._exchanges.values())
        self.indices = {t: i for i, t in enumerate(self.terms)}
        self.placement = []
        self.weak_targets = {}
        self.grouped = blocks is not None
        if not self.grouped:
            if origins is not None or strong is not None:
                raise ValueError("strong and block_origins require blocks")
            self.groups = [[_image(a, (0, 0, 0))] for a in m._spaces]
        else:
            self.groups = [[x if isinstance(x, _image) else _image(x, (0, 0, 0))
                            for x in row] for row in blocks]
        if origins is not None:
            origins = [m.cell.fractional(p) for p in origins]
            if len(origins) != len(self.groups):
                raise ValueError("expected one origin per block")
        for k, group in enumerate(self.groups):
            if not group:
                raise ValueError("empty reference block")
            members = []
            for i, item in enumerate(group):
                a, shift = item.site, item.shift
                data = deepcopy(m._check(a))
                if a in self.location:
                    raise ValueError("overlapping blocks or duplicate translated site")
                self.location[a] = (k, i, shift)
                data["position"] = _add(a.position, shift)
                members.append(data)
            origin = origins[k] if origins is not None else members[0]["position"]
            if self.grouped and all(d["kind"] == "spin" for d in members):
                for d in members:
                    d.pop("kind")
                    d["position"] = _sub(d["position"], origin)
                site = dict(kind="block", spins=members, internal_bonds=[], weak_bonds=[],
                            position=origin)
            else:
                if len(members) != 1 or origin != members[0]["position"]:
                    raise ValueError("matrix sites and existing blocks must remain intact")
                site = members[0]
                if not local:
                    site.pop("kind")
            self.sites.append(site)
        if self.location.keys() != m._spaces.keys():
            raise ValueError("blocks must cover every site exactly once")
        if strong is not None:
            selection = list(strong)
            strong = set(selection)
            if len(strong) != len(selection) or not strong.issubset(self.terms):
                raise ValueError("strong requires distinct exchange handles of this model")
        if reference_exchanges is None:
            reference_exchanges = {}
        elif not self.grouped or not isinstance(reference_exchanges, Mapping):
            raise ValueError("reference_exchanges requires blocks and a mapping of exchange handles to J0")
        for term in reference_exchanges:
            if term not in self.indices:
                raise ValueError("reference_exchanges requires exchange handles of this model")
            if strong is not None and term not in strong:
                raise ValueError("reference_exchanges must select a subset of strong")
        bonds = []
        for term in self.terms:
            a, b, d = self.translate(term.bond)
            left = self.location[term.bond.a][1]+term.left
            right = self.location[term.bond.b][1]+term.right
            if a == b and not any(d):
                key = "internal_bonds" if strong is None or term in strong else "weak_bonds"
                matrix = term.j
                if term in reference_exchanges:
                    matrix, weak = _split_exchange(term.j, reference_exchanges[term])
                    if not any(map(any, matrix)):
                        key, matrix = "weak_bonds", weak
                    elif any(map(any, weak)):
                        target = self.sites[a]["weak_bonds"]
                        self.weak_targets[term] = ("weak_bonds", a, len(target))
                        target.append(dict(a=left, b=right, J=weak))
                target = self.sites[a][key]
                self.placement.append((key, a, len(target)))
                target.append(dict(a=left, b=right, J=matrix))
            else:
                if term in reference_exchanges:
                    raise ValueError("reference_exchanges cannot cross a reference block boundary")
                if strong and term in strong:
                    raise ValueError("strong exchange crosses a reference block boundary")
                item = dict(a=a, b=b, delta=d, J=term.j)
                if local:
                    item.update(left_spin=left, right_spin=right)
                self.placement.append(("bonds", len(bonds)))
                bonds.append(item)
        self.data = dict(name=m.name, lattice=m.cell.lattice, dimension=m.cell.dimension,
                         mu_b=m.mu_b, sites=self.sites, bonds=bonds)
        if m.field is not None:
            self.data["field"] = m.field
        if local:
            self.data["products"] = [self.pair(t.bond, t.left, t.right, t.coefficient)
                                     for t in m._products]

    def translate(self, link):
        self.m._check(link.a)
        self.m._check(link.b)
        a, _, sa = self.location[link.a]
        b, _, sb = self.location[link.b]
        return a, b, _add(link.shift, _sub(sa, sb))

    def opname(self, a, name):
        self.m._operator(a, name)
        if self.m._spaces[a]["kind"] == "spin":
            return f"S{self.location[a][1]}.{name[-1]}"
        return name

    def pair(self, link, left, right, coefficient):
        a, b, d = self.translate(link)
        return dict(a=a, b=b, delta=d[:self.m.cell.dimension],
                    left=self.opname(link.a, left), right=self.opname(link.b, right),
                    coefficient=coefficient)

    def _bond_probe(self, op, sign):
        # The externally chosen orientation fixes the translation of the first
        # endpoint in a spatially modulated derivative.
        def coefficients():
            for i, (term, matrix) in enumerate(_bond_tensors(self.m, op)):
                phase = sign(term.bond.a)
                if op.kind == "bond" and op.args[0][i] != term.bond:
                    phase = sign(term.bond.a, term.bond.shift)
                if phase == -1:
                    matrix = tuple(tuple(-x for x in row) for row in matrix)
                yield term, matrix

        selected = list(coefficients())
        if len(set(t for t, _ in selected)) != len(selected):
            raise ValueError("duplicate probe bond")
        if not self.local:
            tensors = [t for _, t in selected]
            data = dict(kind="bond", bond_indices=[self.placement[self.indices[t]][1]
                                                   for t, _ in selected])
            if all(j == tensors[0] for j in tensors):
                data["tensor"] = tensors[0]
            else:
                data["tensors"] = tensors
            return data
        terms = []
        for t, matrix in selected:
            a, b, delta = self.translate(t.bond)
            l = self.location[t.bond.a][1]+t.left
            r = self.location[t.bond.b][1]+t.right
            for i, row in zip("xyz", matrix):
                for j, value in zip("xyz", row):
                    if value or (i == j == 'x' and not any(any(row) for row in matrix)):
                        terms.append(dict(a=a, b=b, delta=delta, left=f"S{l}.{i}",
                                          right=f"S{r}.{j}", coefficient=value))
        return dict(kind="components", components=terms)

    def _weights(self, weights, sign, site):
        if any(s["kind"] == "local" for s in self.m._spaces.values()):
            raise ValueError("use named component operators for a matrix or mixed cell")
        if weights is None and site is None and all(sign(a) == 1 for a in self.m._spaces):
            return {}

        def atoms(a):
            if self.m._spaces[a]["kind"] == "block":
                return [_atom(a, i) for i in range(len(self.m._spaces[a]["spins"]))]
            return [a]
        order = [x for a in self.m._spaces for x in atoms(a)]
        w = (dict.fromkeys(order, 1) if weights is None and site is None
             else dict(zip(order, _ordered(weights, order, site))))
        return dict(weights=[_real(w[x]) * sign(item.site) for group in self.groups
                             for item in group for x in atoms(item.site)])

    def probe(self, op, wavevector=None):
        q = (0, 0, 0) if wavevector is None else _vec(wavevector)
        if wavevector is not None and any(not (2*x).is_integer() for x in q):
            raise ValueError("static wavevector must be integer or half integer")

        def sign(site, offset=(0, 0, 0)):
            self.m._check(site)
            image = _add(self.location[site][2], offset)
            return -1 if int(round(2*_dot(q, image))) % 2 else 1

        if not isinstance(op, _probe):
            raise TypeError("expected a measurement operator")
        if op.kind in ("spin", "moment"):
            direction, weights, site = op.args
            if len(direction) != 3:
                raise ValueError("spin directions require three components")
            return dict(kind=op.kind, direction=list(map(_real, direction)),
                        **self._weights(weights, sign, site))
        if op.kind in ("bond", "energy"):
            return self._bond_probe(op, sign)
        if op.kind == "onsite":
            matrices = _ordered(op.args[0], self.m._spaces)
            matrices = [_onsite_matrix(h, site)
                        for h, site in zip(matrices, self.m._spaces.values())]
            if self.grouped:
                def negate(v):
                    if hasattr(v, "tolist"):
                        v = v.tolist()
                    return [negate(t) for t in v] if isinstance(v, (list, tuple)) else -v
                matrices = [h if sign(a) == 1 else negate(h)
                            for a, h in zip(self.m._spaces, matrices)]
                return dict(kind="components", components=[
                    dict(a=self.location[a][0], constituent=self.location[a][1], matrix=h)
                    if self.m._spaces[a]["kind"] == "spin"
                    else dict(a=self.location[a][0], matrix=h)
                    for a, h in zip(self.m._spaces, matrices)])
            return dict(kind="onsite", matrices=matrices)
        if not self.local:
            raise ValueError("named local products require a local backend")
        if op.kind == "operator":
            a, name, c = op.args
            left = self.opname(a, name)
            terms = [dict(a=self.location[a][0], left=left)]
            factor = _real(c) * sign(a)
            if factor != 1:
                terms[0]["coefficient"] = factor
        elif op.kind == "product":
            link, left, right, c = op.args
            terms = [self.pair(link, left, right, _real(c)*sign(link.a))]
        elif op.kind == "components":
            terms = []
            for v in op.args[0]:
                data = self.probe(v, wavevector)
                if data["kind"] != "components":
                    raise ValueError("components requires local operator or product terms")
                terms.extend(data["components"])
        else:
            raise ValueError("unknown probe")
        if not terms:
            raise ValueError("empty components")
        return dict(kind="components", components=terms)

    def describe(self):
        rows = []
        for i, group in enumerate(self.groups):
            members = ", ".join(f"{x.site.index}@{x.shift}" for x in group)
            space = self.sites[i]
            dimension = _dimension(space) if self.local else _twice_spin(space["spin"])+1
            rows.append(f"vertex {i}   {members}   dimension {dimension}")
        for term, placement in zip(self.terms, self.placement):
            a, b, d = self.translate(term.bond)
            targets = [placement]
            if term in self.weak_targets:
                targets.append(self.weak_targets[term])
            for part, *indices in targets:
                matrix = (term.j if part == "bonds" else
                          self.sites[a][part][indices[-1]]["J"])
                rows.append(f"{part}   {term.bond.a.index} -> {term.bond.b.index}   "
                            f"vertices {a} -> {b} at {d}   j = {matrix}")
        for term in self.m._products:
            a, b, d = self.translate(term.bond)
            rows.append(f"product   {a}.{term.left} -> {b}.{term.right} at {d}   "
                        f"coefficient = {term.coefficient}")
        return rows

    def site_map(self):
        counts = [len(s.get("spins", [s])) for s in self.sites]
        return _plain(dict(version=1, lattice=self.m.cell.lattice, dimension=self.m.cell.dimension,
                           origins=[s["position"] for s in self.sites],
                           sites=[dict(index=a.index, position=a.position, block=b, constituent=i,
                                       spin_index=sum(counts[:b])+i if self.m._spaces[a]["kind"] == "spin" else None,
                                       image=d) for a, (b, i, d) in sorted(
                                           self.location.items(), key=lambda t: t[0].index)],
                           exchanges=[dict(a=t.bond.a.index, b=t.bond.b.index,
                                           shift=t.bond.shift, target=where,
                                           **({"weak_target": self.weak_targets[t]}
                                              if t in self.weak_targets else {}))
                                      for t, where in zip(self.terms, self.placement)]))
