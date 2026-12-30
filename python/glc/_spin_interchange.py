"""Bilinear spin models shared with Swim, using only public Swim arrays."""
from fractions import Fraction
from math import hypot, isfinite
from numbers import Integral

from .geometry import unit_cell, _shift, _neg
from .model import _real, _tensor, _twice_spin


_identity = _tensor(1)


def _binary64(value):
    value = _real(value)
    if isinstance(value, str):
        value = Fraction(value)
    try:
        x = float(value)
    except OverflowError as exc:
        raise ValueError("coefficient outside binary64 range") from exc
    if not isfinite(x) or (x == 0 and value != 0):
        raise ValueError("coefficient outside binary64 range")
    return x


def _row(values):
    if isinstance(values, (str, bytes)) or len(values) != 3:
        raise ValueError("expected a Cartesian three-vector")
    return tuple(map(_binary64, values))


def _matrix(rows):
    if len(rows) != 3:
        raise ValueError("expected a 3 by 3 matrix")
    return tuple(map(_row, rows))


def spin_model_data(model):
    cell = model.cell
    if not cell.sites or set(cell.sites) != set(model._spaces):
        raise ValueError("expected a populated model with a spin on every site")
    if model._products:
        raise ValueError("operator products cannot be exported as bilinear exchanges")
    frames, fields = [], []
    spin = None
    mu_b = _binary64(model.mu_b)
    for site in cell.sites:
        data = model._spaces[site]
        if data["kind"] != "spin":
            raise ValueError("only physical quantum spins can be exported")
        if data.get("onsite") is not None:
            raise ValueError("onsite terms cannot be exported as bilinear exchanges")
        if spin is not None and spin != data["spin"]:
            raise ValueError("Swim requires a uniform spin")
        spin = data["spin"]
        frames.append(_matrix(data.get("g", _identity)))
        field = data.get("field", model.field)
        if field is None:
            field = (0, 0, 0)
        if isinstance(field, (str, bytes)) or not 1 <= len(field) <= 3:
            raise ValueError("expected one to three laboratory field components")
        h = []
        for component in field:
            x = _binary64(component)
            if mu_b and x and mu_b*x == 0:
                raise ValueError("field energy outside binary64 range")
            h.append(_binary64(mu_b*x))
        fields.append(tuple(h) + (0.,)*(3-len(h)))

    exchanges = [(t.bond.a.index, t.bond.b.index, t.bond.shift, _matrix(t.j))
                 for t in model._exchanges.values()]
    return dict(vectors=list(cell.lattice[:cell.dimension]),
                sites=[_row(cell.cartesian(a.position)) for a in cell.sites],
                frames=frames, fields=fields, spin=float(spin), exchanges=exchanges)


def _half_sum(matrix, reverse, key):
    partner = tuple(zip(*reverse))
    if matrix == partner:
        return matrix

    # Swim compares relative Frobenius norms. Scale first to avoid overflow.
    scale = max(abs(x) for row in matrix + partner for x in row)
    a = [x/scale for row in matrix for x in row]
    b = [x/scale for row in partner for x in row]
    error = hypot(*(x-y for x, y in zip(a, b)))
    if error > 1.e-11 * min(hypot(*a), hypot(*b)):
        raise ValueError(f"inconsistent transposed reverse exchange for {key}")

    # Average before rounding so the intermediate sum need not fit in a double.
    return tuple(tuple(_binary64((Fraction(x)+Fraction(y))/2) for x, y in zip(u, v))
                 for u, v in zip(matrix, partner))


def _physical_exchanges(terms, count, dimension):
    # Swim stores both directions and permits several terms on the same link.
    sums = {}
    for i, j, shift, tensor in terms:
        if any(isinstance(k, bool) or not isinstance(k, Integral) or not 0 <= k < count
               for k in (i, j)):
            raise ValueError("invalid exchange site index")
        key = int(i), int(j), _shift(shift, dimension)
        if i == j and not any(key[2]):
            raise ValueError(f"single-ion exchange at site {i} is unsupported")
        matrix = _matrix(tensor)
        if key in sums:
            matrix = tuple(tuple(_binary64(x+y) for x, y in zip(a, b))
                           for a, b in zip(sums[key], matrix))
        sums[key] = matrix

    for key, matrix in sums.items():
        i, j, shift = key
        reverse = j, i, _neg(shift)
        if reverse not in sums:
            raise ValueError(f"missing reverse exchange for {key}")
        if key < reverse:
            yield i, j, shift, _half_sum(matrix, sums[reverse], key)


def from_swim(cls, model, spin):
    _twice_spin(spin)
    try:
        source = model.cell
        vectors, positions = source.vectors, source.cartesian_positions
        frames, fields, terms = source.frames, model.fields, model.exchanges
    except AttributeError as exc:
        raise TypeError("expected a Swim spin_model with a cell, fields and exchanges") from exc
    cell = unit_cell(*map(_row, vectors))
    sites = [cell.add_site(_row(p)) for p in positions]
    if not sites:
        raise ValueError("expected a populated Swim model")
    result = cls(cell, spin=spin)
    for site, frame, field in zip(sites, frames, fields, strict=True):
        result.set_g(site, _matrix(frame))
        result.set_field(site, _row(field))
    for i, j, shift, tensor in _physical_exchanges(terms, len(sites), cell.dimension):
        result.add_exchange(sites[i], sites[j], shift, tensor)
    return result
