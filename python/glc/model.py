"""Builders for finite local systems. The native solver owns the physics."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import isfinite
from numbers import Integral, Real

from .polynomial import _polynomial


def _order(value, name="order"):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _onsite_matrix(value, site):
    """Resolve symbolic inputs only at the boundary to a matrix request."""
    if not isinstance(value, _polynomial):
        return value
    if site.get("kind", "spin") != "spin" or "spin" not in site:
        raise ValueError("a spin polynomial requires a physical site with an explicit spin")
    return value._matrix(site["spin"], request=True)


def _plain(x):
    if isinstance(x, complex):
        return [float(x.real), float(x.imag)]
    if hasattr(x, "tolist"):
        return _plain(x.tolist())
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, dict):
        if isinstance(x.get("onsite"), _polynomial):
            x = dict(x, onsite=_onsite_matrix(x["onsite"], x))
        return {k: _plain(v) for k, v in x.items()}
    return x


# The native index type must represent the full local dimension 2S+1.
_MAX_TWICE_SPIN = (1 << 31) - 2


def _twice_spin(spin, path="spin"):
    """Convert S without rounding the caller's number through a binary float."""
    error = f"{path} must be a positive integer or half-integer with 2S+1 in the native index range"
    if isinstance(spin, bool):
        raise ValueError(error)
    if isinstance(spin, Integral):
        numerator, denominator = int(spin), 1
    elif isinstance(spin, Fraction):
        numerator, denominator = spin.numerator, spin.denominator
    elif isinstance(spin, (Real, Decimal)) and hasattr(spin, "as_integer_ratio"):
        # Preserve exactly representable inputs such as 0.5 from older builders.
        if isinstance(spin, Decimal) and not spin.is_finite():
            raise ValueError(error)
        if not 0.5 <= spin <= _MAX_TWICE_SPIN // 2:
            raise ValueError(error)
        numerator, denominator = spin.as_integer_ratio()
    else:
        raise ValueError(error)
    doubled, remainder = divmod(2 * int(numerator), int(denominator))
    if remainder or not 1 <= doubled <= _MAX_TWICE_SPIN:
        raise ValueError(error)
    return doubled


def _native_spin(value, path):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= _MAX_TWICE_SPIN:
        raise ValueError(f"{path} must be an integer in 1..{_MAX_TWICE_SPIN}")
    return int(value)


def _physical_spin(doubled):
    return doubled // 2 if doubled % 2 == 0 else Fraction(doubled, 2)


def _real(x):
    if isinstance(x, bool):
        raise ValueError("expected a real number")
    if isinstance(x, (Integral, Fraction)):
        return x  # Exact values may exceed the floating-point range.
    if isinstance(x, str):
        Fraction(x)  # exact decimal or ratio
    elif isinstance(x, Decimal):
        if not x.is_finite():
            raise ValueError("expected a finite real number")
    elif not isinstance(x, Real) or not isfinite(x):
        raise ValueError("expected a finite real number")
    return x


def _tensor(value, dim=3):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (Real, Decimal, str)):
        v = _real(value)
        if dim is None:
            return v  # a probe can be declared before the ambient dimension is known
        return tuple(tuple(v if i == k else 0 for i in range(dim)) for k in range(dim))
    try:
        rows = tuple(tuple(map(_real, row)) for row in value)
    except TypeError as err:
        raise ValueError("expected a real scalar or a square tensor") from err
    if dim is None:
        dim = len(rows)
    if not dim or len(rows) != dim or any(len(r) != dim for r in rows):
        raise ValueError(f"expected a {dim} by {dim} tensor")
    return rows


def _site_spins(config, *, native):
    """Translate only physical sites, never a symmetry generator's spin matrix."""
    def site(value, path):
        if not isinstance(value, Mapping):
            raise ValueError(f"{path} must be a site dictionary")
        data = dict(value)
        if "S" in data:
            raise ValueError(f"{path}.S is unsupported, use spin")
        if "spin" in data and "twice_spin" in data:
            raise ValueError(f"{path} cannot specify both spin and twice_spin")
        if "spin" in data or "twice_spin" in data:
            if data.get("kind", "spin") != "spin":
                raise ValueError(f"{path} can only specify spin on a physical spin site")
            if "spin" in data:
                doubled = _twice_spin(data.pop("spin"), f"{path}.spin")
            else:
                doubled = _native_spin(data.pop("twice_spin"), f"{path}.twice_spin")
            data["spin"] = _physical_spin(doubled)
            if native and isinstance(data.get("onsite"), _polynomial):
                data["onsite"] = _plain(_onsite_matrix(data["onsite"], data))
            if native:
                del data["spin"]
                data["twice_spin"] = doubled
        elif native and isinstance(data.get("onsite"), _polynomial):
            raise ValueError(f"{path}.onsite needs an explicit spin")
        if native and data.get("kind", "spin") == "spin" and isinstance(
                data.get("g"), (Real, Decimal, str)):
            data["g"] = _tensor(data["g"])
        if data.get("kind") == "block" and "spins" in data:
            data["spins"] = [site(s, f"{path}.spins[{i}]")
                             for i, s in enumerate(data["spins"])]
        return data

    model = config.get("model")
    if isinstance(model, Mapping) and "sites" in model:
        if "spin" in model or "twice_spin" in model:
            raise ValueError("specify spin on each physical model.sites entry")
        config["model"] = dict(model)
        config["model"]["sites"] = [site(s, f"model.sites[{i}]")
                                    for i, s in enumerate(model["sites"])]
    return config


def _spin(spin, **kwargs):
    if kwargs.get("g") is not None:
        kwargs["g"] = _tensor(kwargs["g"])
    return dict(spin=_physical_spin(_twice_spin(spin)),
                **{k: v for k, v in kwargs.items() if v is not None})


@dataclass(frozen=True)
class _Spin:
    owner: Block
    index: int


@dataclass(frozen=True)
class _Endpoint:
    owner: Model
    vertex: int
    spin: int


@dataclass(frozen=True)
class _Vertex:
    owner: Model
    index: int
    block: Block | None
    count: int

    def __getitem__(self, spin):
        if (not isinstance(spin, _Spin) or spin.owner is not self.block
                or not 0 <= spin.index < self.count):
            raise ValueError("spin does not belong to this placed block")
        return _Endpoint(self.owner, self.index, spin.index)


class Block:
    """A product of physical spins with strong and optional weak internal bonds."""
    def __init__(self):
        self._data = dict(kind="block", spins=[], internal_bonds=[], weak_bonds=[])

    def add_spin(self, spin, position=None, *, g=None, onsite=None, field=None):
        """Add a physical spin. Its position is an offset from the block origin."""
        spins = self._data["spins"]
        spins.append(_spin(spin, position=position, g=g, onsite=onsite, field=field))
        return _Spin(self, len(spins) - 1)

    def add_exchange(self, a, b, J, *, part="H0"):
        """Add an internal exchange to part='H0' or part='V' in the direct request builder."""
        if part not in ("H0", "V"):
            raise ValueError("part must be H0 or V")
        if any(not isinstance(x, _Spin) or x.owner is not self for x in (a, b)) or a == b:
            raise ValueError("expected two distinct spins in this block")
        key = "internal_bonds" if part == "H0" else "weak_bonds"
        self._data[key].append(dict(a=a.index, b=b.index, J=J))


class Model:
    """A periodic array of spins, composite blocks or named local matrices."""
    def __init__(self, dimension=1, *, name="local_model", lattice=None, field=None, mu_b=1):
        if type(dimension) is not int or dimension not in (1, 2, 3):
            raise ValueError("dimension must be 1, 2 or 3")
        self._data = dict(name=name, dimension=dimension, sites=[], bonds=[], products=[], mu_b=mu_b)
        if lattice is not None:
            self._data["lattice"] = lattice
        if field is not None:
            self._data["field"] = field

    def _add(self, data, block=None, count=0):
        sites = self._data["sites"]
        sites.append(deepcopy(data))
        return _Vertex(self, len(sites)-1, block, count)

    def add_site(self, block, position=None):
        """Place a snapshot. Reuse the same block at several basis positions."""
        if not isinstance(block, Block) or not block._data["spins"]:
            raise ValueError("expected a nonempty Block")
        data = dict(block._data)
        if position is not None:
            data["position"] = position
        return self._add(data, block, len(data["spins"]))

    def add_spin(self, spin, position=None, *, g=None, onsite=None, field=None):
        """Add a physical spin, for example spin=Fraction(3, 2)."""
        return self._add(_spin(spin, kind="spin", position=position, g=g, onsite=onsite, field=field), count=1)

    def add_local(self, h0, operators, position=None, *, v=None, offsets=None, physical_spins=None):
        """Place a named matrix space at a fractional position in a direct request."""
        data = dict(kind="local", h0=h0, operators=operators)
        for k, x in dict(position=position, v=v, offsets=offsets, physical_spins=physical_spins).items():
            if x is not None:
                data[k] = x
        return self._add(data)

    def _endpoint(self, x):
        if isinstance(x, _Vertex) and x.count == 1:
            x = _Endpoint(x.owner, x.index, 0)
        if not isinstance(x, _Endpoint) or x.owner is not self:
            raise ValueError("select a physical spin of this model")
        return x

    def add_exchange(self, a, b, shift, J, *, name=None):
        """Couple physical spin endpoints with exchange J. The shift translates b."""
        a, b = self._endpoint(a), self._endpoint(b)
        bond = dict(a=a.vertex, left_spin=a.spin, b=b.vertex, right_spin=b.spin, delta=shift, J=J)
        if name is not None:
            bond["id"] = name
        self._data["bonds"].append(bond)

    def add_product(self, a, left, b, right, shift, coefficient=1, *, name=None):
        """Couple named operators on two vertices. The shift translates b."""
        if any(not isinstance(x, _Vertex) or x.owner is not self for x in (a, b)):
            raise ValueError("select two vertices of this model")
        term = dict(a=a.index, left=left, b=b.index, right=right,
                    delta=shift, coefficient=coefficient)
        if name is not None:
            term["id"] = name
        self._data["products"].append(term)

    def to_dict(self):
        """An editable model with physical spins represented by int or Fraction."""
        return _plain(self._data)

    def request(self, *, kind="local_product", order=4, limits=None, probes=None,
                observable=None, observables=None, static_response=None, static_structure=None, symmetry=None,
                wave_storage=None, **options):
        """Return an editable glc.run input. Extra options enter the expansion dictionary."""
        data = dict(model=self.to_dict(), expansion=dict(kind=kind, order=order, **options))
        if symmetry is not None:
            data["symmetry"] = dict(enabled=symmetry) if isinstance(symmetry, bool) else symmetry
        if wave_storage is not None:
            if wave_storage not in ("auto", "dense", "sparse"):
                raise ValueError("wave_storage must be auto, dense or sparse")
            if limits and ("sparse_waves" in limits or "wave_storage" in limits):
                raise ValueError("set wave_storage only once")
            limits = dict(limits or {}, wave_storage=wave_storage)
        if limits is not None:
            data["limits"] = limits
        if probes is not None:
            data["dynamics"] = dict(probes=probes)
        if observable is not None:
            data["observable"] = observable
        if observables is not None:
            data["observables"] = observables
        if static_response is not None:
            data["static_response"] = static_response
        if static_structure is not None:
            data["static_structure"] = static_structure
        return _plain(data)
