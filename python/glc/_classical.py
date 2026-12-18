"""Classical model declarations. Native preparation owns projection."""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

from .model import _real, _tensor
from .polynomial import _polynomial


def _vector(v, n):
    values = tuple(_real(x) for x in v)
    if len(values) != n:
        raise ValueError(f"expected {n} real spin components")
    return values


@dataclass(frozen=True)
class _classical_spin:
    n: int
    d: int
    frame: str
    values: tuple

    def site(self, g=None, onsite=None, field=None):
        data = dict(kind="classical", components=self.n, ambient=self.d)
        if self.frame:
            data[self.frame] = self.values
        if g is not None:
            data["g"] = _tensor(g, self.d)
        if field is not None:
            data["field"] = _vector(field, self.d)
        if onsite is not None:
            _check_polynomial(onsite, self.d)
            data["onsite"] = onsite
        return data


def classical_spin(n, *, embedding=None):
    """Unit spin with n intrinsic components and optional D by n orthonormal columns."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("a classical spin needs a positive integer dimension")
    n = int(n)
    if embedding is None:
        return _classical_spin(n, max(3, n), "", ())
    rows = tuple(_vector(row, n) for row in embedding)
    if len(rows) < n:
        raise ValueError("embedding must have at least as many rows as columns")
    return _classical_spin(n, len(rows), "embedding", rows)


def classical_ising(*, axis=(0, 0, 1)):
    """A unit sign along a physical axis. Normalization uses the calculation arithmetic."""
    return _classical_spin(1, 3, "axis", _vector(axis, 3))


def classical_planar(*, normal=(0, 0, 1)):
    """Uniform unit circle in the plane perpendicular to the supplied normal."""
    return _classical_spin(2, 3, "normal", _vector(normal, 3))


def classical_heisenberg():
    """Uniform unit vector in three dimensions."""
    return classical_spin(3)


def _check_polynomial(p, d):
    if not isinstance(p, _polynomial) or p.dimension != d:
        raise ValueError(f"expected a spin polynomial in {d} ambient coordinates")


def _record(p, d):
    _check_polynomial(p, d)
    return dict(dimension=d, terms=[dict(powers=k, coefficient=c) for k, c in p.terms.items()])


def as_classical(m, *, spin=None, onsite=None):
    """Convert an ordinary quantum spin model to unit spins with unchanged physical couplings.

    The default is a unit Heisenberg model. Pass one descriptor or a complete
    site mapping. Replace matrix-only anisotropies with ambient polynomials
    in onsite={site: expression}, or explicitly remove one with None.
    """
    from .hamiltonian import model
    if not isinstance(m, model) or not m._spaces:
        raise ValueError("expected a populated quantum spin model")
    if tuple(m._spaces) != m.cell.sites:
        raise ValueError("cell changed outside the model")
    if spin is None:
        spin = classical_heisenberg()
    sites = m._spaces
    choices = spin if isinstance(spin, Mapping) else dict.fromkeys(sites, spin)
    if set(choices) != set(sites):
        raise ValueError("provide one classical descriptor per physical site")
    if onsite is None:
        onsite = {}
    if not isinstance(onsite, Mapping) or set(onsite).difference(sites):
        raise ValueError("onsite overrides must use this model's site handles")
    unresolved = []
    out = m._snapshot()
    out._incremental = False
    for a, s in sites.items():
        if s["kind"] != "spin":
            raise ValueError(f"site {a.index} is {s['kind']}, conversion requires ungrouped quantum spins")
        spec = choices[a]
        if not isinstance(spec, _classical_spin) or spec.d != 3:
            raise ValueError("quantum conversion requires a classical descriptor in three ambient dimensions")
        p = onsite.get(a, s.get("onsite"))
        if p is not None and not isinstance(p, _polynomial):
            unresolved.append(a.index)
            continue
        out._spaces[a] = spec.site(s.get("g"), p, s.get("field"))
    if unresolved:
        raise ValueError(f"onsite matrices at sites {unresolved} require polynomial or None overrides")
    return out


def _directions(m, v, make):
    if not isinstance(v, Mapping):
        return make(v)
    if set(v) != set(m._spaces):
        raise ValueError("provide a direction for each site")
    return {a: make(d) for a, d in v.items()}


def as_classical_ising(m, *, axis=(0, 0, 1), onsite=None):
    """Convert to local Ising signs along one common axis or an axis map."""
    return as_classical(m, spin=_directions(m, axis, lambda d: classical_ising(axis=d)), onsite=onsite)


def as_classical_planar(m, *, normal=(0, 0, 1), onsite=None):
    """Convert to unit circles using one common normal or a normal map."""
    return as_classical(m, spin=_directions(m, normal, lambda d: classical_planar(normal=d)), onsite=onsite)


def as_classical_heisenberg(m, *, onsite=None):
    """Convert to three-dimensional unit spins with all original couplings."""
    return as_classical(m, onsite=onsite)


class _classical_layout:
    local = grouped = False

    def __init__(self, m):
        if tuple(m._spaces) != m.cell.sites:
            raise ValueError("cell changed after conversion, convert the model again")
        self.m = m
        self.d = next(iter(m._spaces.values()))["ambient"]
        self.sites = []
        for a, s in m._spaces.items():
            data = dict(s, position=a.position)
            if "onsite" in data:
                data["onsite"] = _record(data["onsite"], self.d)
            self.sites.append(data)
        self.terms = list(m._exchanges.values())
        self.indices = {t: k for k, t in enumerate(self.terms)}

        def link(b):
            return dict(a=b.a.index, b=b.b.index, delta=b.shift)

        self.data = dict(classical_schema="v1", dimension=m.cell.dimension,
                         lattice=m.cell.lattice, sites=self.sites, name=m.name, mu_b=m.mu_b,
                         bonds=[dict(link(t.bond), J=t.j) for t in self.terms])
        if m.field is not None:
            self.data["field"] = _vector(m.field, self.d)
        if m._products:
            self.data["products"] = [dict(link(t.bond), left=t.left, right=t.right,
                                          coefficient=_real(t.coefficient)) for t in m._products]

    def probe(self, op):
        from .operators import _probe, _ordered, _bond_tensors
        if not isinstance(op, _probe):
            raise TypeError("expected a measurement operator")
        if op.kind in ("spin", "moment"):
            d, weights, site = op.args
            result = dict(kind=op.kind, direction=_vector(d, self.d))
            if weights is not None or site is not None:
                result["weights"] = [_real(w) for w in _ordered(weights, self.m._spaces, site)]
            return result
        if op.kind == "onsite":
            return dict(kind="onsite", polynomials=[_record(p, self.d) for p in
                        _ordered(op.args[0], self.m._spaces)])
        if op.kind in ("bond", "energy"):
            selected = list(_bond_tensors(self.m, op))
            indices = [self.indices[t] for t, j in selected]
            if len(set(indices)) != len(indices):
                raise ValueError("duplicate probe bond")
            return dict(kind="bond", bond_indices=indices, tensors=[j for t, j in selected])
        raise ValueError("classical thermal probes support spin, moment, onsite and bond operators")

    def site_map(self):
        return dict(version=1, lattice=self.m.cell.lattice, dimension=self.m.cell.dimension,
                    origins=[a.position for a in self.m._spaces],
                    sites=[dict(index=a.index, position=a.position, block=a.index, constituent=0,
                                spin_index=a.index, image=(0, 0, 0)) for a in self.m._spaces],
                    exchanges=[dict(a=t.bond.a.index, b=t.bond.b.index, shift=t.bond.shift,
                                    target=("bonds", k)) for k, t in enumerate(self.terms)])

    def describe(self):
        return [f"site {i}   unit spin N={s['components']}   ambient D={self.d}"
                for i, s in enumerate(self.sites)]
