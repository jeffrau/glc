"""Linear combinations and spatial moments of saved, ordered response data."""
from __future__ import annotations

import cmath
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

from .geometry import _add, _dot, _site, _sub, _unit, _vec, unit_cell
from .model import _order

_ZERO = (0, 0, 0)
_AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def _number(x):
    if isinstance(x, (bool, str, bytes)):
        raise ValueError("expected a finite coefficient")
    z = complex(x)
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise ValueError("expected a finite coefficient")
    return z


def terms(op):
    """A single saved selector or a flat linear combination of selectors."""
    if not isinstance(op, Mapping):
        return [(op, 1.)]
    if not op:
        raise ValueError("empty operator combination")
    return [(k, _number(v)) for k, v in op.items()]


def real_terms(op):
    for key, z in terms(op):
        if not isinstance(key, str) or z.imag:
            raise ValueError("source combinations require named channels and real coefficients")
        yield key, z.real


def channel_index(names, name):
    if name not in names:
        raise KeyError(f"unknown response channel {name!r}")
    if names.count(name) != 1:
        raise ValueError(f"ambiguous response channel {name!r}")
    return names.index(name)


class StaticResponse:
    """Saved zero-temperature energy derivatives per physical spin or cell."""

    def __init__(self, result, per):
        if "static_response" not in result:
            raise ValueError("no saved static response, request add_static_response() before running")
        _divisor(result, per)
        self.kind = result["static_response"]["kind"]
        self.per = per
        self._result = result

    @property
    def energy_derivative(self):
        """First derivative with the sign of the requested linear insertion."""
        return self._result.series(f"energy_derivative_per_{self.per}")

    @property
    def energy_second_derivative(self):
        """Second derivative including any quadratic contact term."""
        return self._result.series(f"energy_second_derivative_per_{self.per}")

    @property
    def susceptibility(self):
        """Minus the second derivative for a field."""
        if self.kind != "field":
            raise ValueError("susceptibility requires a field response")
        return self._result.series(f"susceptibility_per_{self.per}")

    @property
    def gap(self):
        """Energy of the pole selected by the field, independent of normalization."""
        if "response_gap" not in self._result.series_names:
            raise ValueError("request add_static_response(..., gap=True) with inverse_response")
        return self._result.series("response_gap")

    @property
    def stiffness(self):
        """Second derivative for a twist."""
        if self.kind != "twist":
            raise ValueError("stiffness requires a twist response")
        return self._result.series(f"stiffness_per_{self.per}")


class FrequencyMoments(tuple):
    """Complex moments in power order, with explicit projections onto either part."""

    @property
    def real(self):
        """Real parts in the original power order."""
        return tuple(z.real for z in self)

    @property
    def imag(self):
        """Imaginary parts in the original power order."""
        return tuple(z.imag for z in self)


@dataclass(frozen=True)
class _spin_index:
    """Constituent number in compiled order, including translated blocks."""
    index: int


def physical_spin(result, site):
    if isinstance(site, _spin_index):
        return site.index, _ZERO
    if isinstance(site, _site):
        if site not in getattr(result, "_physical_handles", ()):
            raise ValueError("use a site from this calculation or an original site index")
        site = site.index
    i = _order(site, "site")
    model = result["input"]["model"]
    if hasattr(result, "_site_map"):
        rows = result._site_map["sites"]
        if i >= len(rows) or rows[i]["spin_index"] is None:
            raise ValueError("expected an original physical spin")
        return rows[i]["spin_index"], tuple(rows[i]["image"])
    if i >= len(model["sites"]) or model["sites"][i].get("kind", "spin") not in ("spin", "classical"):
        raise ValueError("a grouped result requires its original site map")
    return sum(len(s.get("spins", [s])) for s in model["sites"][:i]), _ZERO


def _probe_specs(result, section):
    # Spatial susceptibilities reuse the thermal sources.
    data = result["input"]
    return (data["observables"] if section == "spatial_susceptibilities" else
            data[section]["probes"])


def _selectors(result, op, section, names):
    cfg = _probe_specs(result, section)
    default_kind = "components" if "local_schema" in result else "spin"
    for key, weight in terms(op):
        spin, shift = None, _ZERO
        if isinstance(key, tuple) and len(key) == 2:
            name, site = key
            channel = channel_index(names, name)
            if cfg[channel].get("kind", default_kind) not in ("spin", "moment"):
                raise ValueError("site selection requires a spin or moment channel")
            spin, shift = physical_spin(result, site)
        elif isinstance(key, str):
            channel = channel_index(names, key)
        elif section in ("static_structure", "frequency_moments", "ground_frequency_moments",
                         "thermal_frequency_moments", "quantum_fisher_information", "spatial_susceptibilities"):
            # A raw component index uses the compiled cell origin.
            index = _order(key, "component")
            if index >= len(result[section]["components"]):
                raise ValueError("static pair component index out of range")
            yield None, index, shift, weight
            continue
        else:
            raise ValueError("expected a probe name or (name, site)")
        yield channel, spin, shift, weight


def _components(result, op, *, physical=False, section="static_structure"):
    s = result[section]
    weights = {}
    images = {}
    if physical and hasattr(result, "_site_map"):
        images = {f"spin_{row['spin_index']}": tuple(row["image"])
                  for row in result._site_map["sites"] if row["spin_index"] is not None}
    for channel, spin, shift, factor in _selectors(result, op, section, s["channels"]):
        if channel is None:
            ids = [spin]
        else:
            ids = [k for k, row in enumerate(s["components"]) if row["channel"] == channel and
                   (spin is None or row["id"] == f"spin_{spin}")]
            if spin is not None and not ids:
                # Ordinary spin inputs omit exactly zero projections, including
                # sites masked by weights. They contribute zero in a linear sum.
                if not any(row["channel"] == channel for row in s["components"]):
                    continue
                if not all(row["id"].startswith("spin_") for row in s["components"]
                           if row["channel"] == channel):
                    raise ValueError("physical spin is absent from this channel")
        if physical and channel is not None and spin is None:
            kind = _probe_specs(result, section)[channel].get("kind")
            use_images = kind in ("spin", "moment")
        else:
            use_images = False
        for i in ids:
            origin = images.get(s["components"][i]["id"], shift) if use_images else shift
            key = (i, origin) if physical else i
            weights[key] = weights.get(key, 0.) + factor
    return weights


def _divisor(result, per):
    if per not in ("cell", "site"):
        raise ValueError("per must be 'site' or 'cell'")
    if per == "cell":
        return 1
    if not result.get("sites_per_cell"):
        raise ValueError("physical spin count is unspecified, use per='cell'")
    return result["sites_per_cell"]


def _ensure_static(result, ops, q):
    if "static_structure" not in result:
        for op in ops:
            for key, _ in terms(op):
                if isinstance(key, tuple) and len(key) == 2:
                    key = key[0]
                if not isinstance(key, str):
                    raise ValueError("component indices require saved static_structure data")
                if getattr(result, "_live_thermal", False):
                    result._thermal_index(key)
        result._ensure_equal_time(q)
    return result["static_structure"]


def _sum_rows(rows, n):
    from . import _complex_coefficient
    values = [0j] * (n + 1)
    for row, weight in rows:
        if len(row) != len(values):
            raise ValueError("inconsistent covariance order")
        for k, z in enumerate(row):
            values[k] += weight * _complex_coefficient(z)
    return values


def _series(result, values, name, per):
    from . import ComplexSeries
    variable = "beta" if result["backend"] == "high_temperature" else "lambda"
    return ComplexSeries(values, variable=variable, normalization=f"per {per}", name=name)


def _check_real(values):
    if any(abs(z.imag) > 1e-10 * (1 + abs(z)) for z in values):
        raise ValueError("non-real diagonal fluctuation")


def _real(series):
    _check_real(series.coefficients)
    return series.real


def _cell(result):
    m = result["input"]["model"]
    return unit_cell(*m.get("lattice", _AXES), dimension=m.get("dimension", 1),
                     coordinates="fractional")


def _spatial_weight(cell, direction):
    # Derivatives are with respect to physical wave number, not Miller indices.
    if direction is not None:
        axis = _unit(_vec(direction))
        return lambda d: _dot(cell.cartesian(d), axis)**2
    axes = []
    for v in cell.lattice[:cell.dimension]:
        for u in axes:
            v = _sub(v, tuple(_dot(v, u)*x for x in u))
        axes.append(_unit(v))

    def mean_square(delta):
        r = cell.cartesian(delta)
        return sum(_dot(r, u)**2 for u in axes) / len(axes)
    return mean_square


def spatial_susceptibility(result, first, second, q, per):
    """Reduce saved, connected Kubo rows. Never trigger a new thermal solve."""
    section = result.get("spatial_susceptibilities")
    pairs = set(map(tuple, section["pairs"])) if section else set()
    divisor = _divisor(result, per)
    left = tuple(real_terms(first))
    right = left if second is None else tuple(real_terms(second))
    for a, _ in left:
        for b, _ in right:
            i, j = result._thermal_index(a), result._thermal_index(b)
            if (min(i, j), max(i, j)) not in pairs:
                raise ValueError(f"missing spatial susceptibility for {a!r}, {b!r}. "
                                 f"Use add_susceptibility({a!r}, {b!r}, spatial=True) before run()")

    def components(source):
        weights = dict(source)
        return {i: weights[section["channels"][row["channel"]]]
                for i, row in enumerate(section["components"])
                if section["channels"][row["channel"]] in weights}

    quad = result.get("arithmetic") == "quad"
    data = dict(section, covariance=_expanded_rows(section["covariance"]))
    rows = _fourier_rows(data, components(left), components(right), q,
                         1 if quad else divisor, exact_quarters=True)
    values = _moment_sum(rows, result.order-1, quad=quad, divisor=divisor)
    series = _series(result, values, "susceptibility", per)
    return _real(series) if second is None or first == second else series


def susceptibility_at(result, first, second, delta):
    from . import ComplexSeries
    d = _check_delta(result, delta, True)
    section = "spatial_susceptibilities"
    if section not in result:
        raise ValueError("no saved spatial susceptibility")
    s = result[section]

    def resolve(op):
        ids = {channel if channel is not None else s["components"][spin]["channel"]
               for channel, spin, _, _ in _selectors(result, op, section, s["channels"])}
        return ids, _components(result, op, physical=True, section=section)

    a, left = resolve(first)
    b, right = resolve(first if second is None else second)
    pairs = set(map(tuple, s["pairs"]))
    if any((min(i, j), max(i, j)) not in pairs for i in a for j in b):
        raise ValueError("missing spatial susceptibility for requested pair")
    table = dict(s, covariance=_expanded_rows(s["covariance"]))
    rows = ((v, w) for r, v, w in _real_space_rows(table, left, right) if r == d)
    values = _moment_sum(rows, result.order - 1, quad=result.get("arithmetic") == "quad")
    return ComplexSeries(values, variable="beta", name="susceptibility",
                         normalization="ordered pair without cell divisor")


def _saved_covariance(result, s, first, second, q, divisor):
    if isinstance(first, str) and isinstance(second, str):
        i, j = (channel_index(s["channels"], op) for op in (first, second))
        for point in s["momenta"]:
            if _vec(point["q"]) == q:
                from . import _complex_coefficient
                scale = (result.get("sites_per_cell") or 1) / divisor
                values = [scale * _complex_coefficient(t[i][j]) for t in point["tensor_series"]]
                if len(values) != result.order + 1:
                    raise ValueError("inconsistent covariance order")
                return values
    return None


def covariance(result, first, second, momentum, per, spatial=None):
    divisor = _divisor(result, per)
    q = _vec(momentum)
    s = _ensure_static(result, [first, second], q)
    if spatial is None:
        values = _saved_covariance(result, s, first, second, q, divisor)
        if values is not None:
            return _series(result, values, f"covariance({first},{second})", per)
    left = _components(result, first)
    right = _components(result, second)
    rows = _fourier_rows(s, left, right, q, divisor, spatial)
    return _series(result, _sum_rows(rows, result.order), "covariance", per)


def _fourier_rows(s, left, right, q, divisor, spatial=None, *, exact_quarters=False):
    components = s["components"]
    for row in s["covariance"]:
        i, j = row["a"], row["b"]
        weight = left.get(i, 0.).conjugate() * right.get(j, 0.)
        if not weight:
            continue
        d = _add(row["delta"], _sub(components[j]["position"], components[i]["position"]))
        turns = math.remainder(_dot(q, d), 1.)
        # Avoid an inexact sine at a real sign. Never snap nearby wavevectors.
        if exact_quarters and (4 * turns).is_integer():
            phase = (1, 1j, -1, -1j)[int(4 * turns) % 4]
        else:
            phase = cmath.exp(2j * math.pi * turns)
        if spatial is not None:
            weight *= spatial(d)
        yield row["coefficients"], weight * phase / divisor


def _resolved_covariance(result, rows, saved=None):
    """Resolve each order against its own weighted terms, even for saved Fourier values."""
    from . import Series, _complex_coefficient
    entries = list(rows)
    if any(len(row) != result.order + 1 for row, _ in entries):
        raise ValueError("inconsistent covariance order")
    values, sizes = [], []
    for k in range(result.order + 1):
        terms = [w * _complex_coefficient(row[k]) for row, w in entries]
        sizes.append(math.fsum(map(abs, terms)))
        if saved is None:
            values.append(complex(math.fsum(z.real for z in terms), math.fsum(z.imag for z in terms)))
    series = _real(_series(result, values if saved is None else saved, "covariance", "cell"))
    return Series((x if abs(x) > 1e-13 * size else 0.
                   for x, size in zip(series.coefficients, sizes)), variable=series.variable)


def length_squared(result, op, momentum, direction):
    from . import Series
    q = _vec(momentum)
    spatial = _spatial_weight(_cell(result), direction)
    s = _ensure_static(result, [op], q)
    parts = _components(result, op)
    divisor = _divisor(result, "cell")
    saved = _saved_covariance(result, s, op, op, q, divisor)
    denominator = _resolved_covariance(result, _fourier_rows(s, parts, parts, q, divisor), saved)
    numerator = _resolved_covariance(result, _fourier_rows(s, parts, parts, q, divisor, spatial))
    # The connected structure factor can start above order zero at T=0.
    # Cancel shared leading zeros and report only the remaining known order.
    n = next((i for i, x in enumerate(denominator.coefficients) if x != 0), None)
    if n is None or any(numerator.coefficients[:n]):
        raise ValueError("vanishing structure factor, no regular correlation-length series")
    ratio = numerator.shifted(-n) / (2 * denominator.shifted(-n))
    return Series(ratio.coefficients, variable=denominator.variable,
                  name="correlation_length_squared", normalization="squared lattice length units")


def _real_space_rows(s, left, right):
    # One component may appear both at its compiled origin and at a physical
    # site displaced from the block origin. Keep these contributions distinct.
    def by_component(weights):
        groups = {}
        for (i, shift), weight in weights.items():
            groups.setdefault(i, []).append((shift, weight))
        return groups

    a, b = by_component(left), by_component(right)
    for row in s["covariance"]:
        for si, u in a.get(row["a"], ()):
            for sj, v in b.get(row["b"], ()):
                if row.get("known_order", len(row["coefficients"])-1) != len(row["coefficients"])-1:
                    raise ValueError("invalid static series length")
                yield _add(row["delta"], _sub(sj, si)), row["coefficients"], u.conjugate() * v


def connected_correlations(result, first, second):
    s = _ensure_static(result, [first, second], _ZERO)
    left = _components(result, first, physical=True)
    right = _components(result, second, physical=True)
    by_delta = {}
    for d, coeffs, w in _real_space_rows(s, left, right):
        by_delta.setdefault(d, []).append((coeffs, w))
    out = {}
    for d, rows in sorted(by_delta.items()):
        values = tuple(_sum_rows(rows, result.order))
        if any(values):
            out[d] = values
    return out


def _check_delta(result, delta, connected):
    if type(connected) is not bool:
        raise ValueError("connected must be Boolean")
    d = tuple(delta)
    if not 1 <= len(d) <= 3 or any(isinstance(i, bool) or not isinstance(i, Integral)
                                   or not -(2**31) <= i < 2**31 for i in d):
        raise ValueError("delta must contain one to three integer cell coordinates")
    d += (0,) * (3-len(d))
    if any(d[result["input"]["model"].get("dimension", 1):]):
        raise ValueError("static pair outside periodic dimensions")
    return d


def _expanded_rows(rows):
    # Keep residuals separate until the final sum, especially at conserved zeros.
    for row in rows:
        yield row
        if "residuals" in row:
            yield dict(row, coefficients=row["residuals"])


def _moment_sum(rows, order, *, quad=False, divisor=1):
    from . import _complex_coefficient
    entries = [(v, w) for v, w in rows if w]
    if any(len(v) != order+1 for v, _ in entries):
        raise ValueError("inconsistent frequency moment order")

    if quad:
        from ._quad import weighted_moments
        return weighted_moments(entries, order, divisor)

    def add(k):
        values = [w * _complex_coefficient(v[k]) for v, w in entries]
        return complex(math.fsum(x.real for x in values), math.fsum(x.imag for x in values))
    return tuple(add(k) for k in range(order+1))


def fisher(result, first, second, momentum, per, *, delta=None):
    from . import ComplexSeries, _complex_coefficient
    kind = result["input"]["expansion"]["kind"]
    pure = kind in ("high_field", "ising", "local_product")
    section = "static_structure" if pure else "quantum_fisher_information"
    if section not in result:
        request = "add_static_structure_factor" if pure else "add_quantum_fisher_information"
        raise ValueError(f"no saved QFI data, request {request}() before running")
    b = first if second is None else second
    physical = delta is not None
    if physical:
        delta = _check_delta(result, delta, True)
    if result.get("arithmetic") == "rational":
        return result._project_exact(section, first, b, momentum, per, delta=delta,
                                     real=second is None)
    left = _components(result, first, physical=physical, section=section)
    right = _components(result, b, physical=physical, section=section)
    data = result[section]
    def entries():
        for row in _expanded_rows(data["covariance"]):
            if pure:
                # Symmetrize in the Hermitian component basis, before
                # applying the phases or complex probe coefficients.
                yield dict(row, coefficients=[[4*_complex_coefficient(z).real, 0]
                                              for z in row["coefficients"]])
            else:
                yield row
    table = dict(data, covariance=entries())
    quad = result.get("arithmetic") == "quad"
    if physical:
        rows = ((v, w) for d, v, w in _real_space_rows(table, left, right) if d == delta)
        return ComplexSeries(_moment_sum(rows, result.order, quad=quad),
                             variable="lambda" if pure else "beta", name="qfi",
                             normalization="ordered pair without cell divisor")
    divisor = _divisor(result, per)
    rows = _fourier_rows(table, left, right, _vec(momentum), 1 if quad else divisor,
                         exact_quarters=True)
    values = _moment_sum(rows, result.order, quad=quad, divisor=divisor)
    series = _series(result, values, "qfi", per)
    return _real(series) if second is None else series


def _ground_power(value):
    if (isinstance(value, bool) or not isinstance(value, Integral)
            or not -(2**31-1) < value < 2**31-1):
        raise ValueError("expected a signed integer frequency power in range")
    return int(value)


class _moment_series:
    """Shared Fourier, real-space and component algebra for series of moments."""
    _moment_section = "thermal_frequency_moments"
    _moment_variable = "beta"

    @staticmethod
    def _moment_power(value):
        return _order(value, "frequency power")

    def _moment_powers(self):
        if self._moment_section not in self:
            raise ValueError("no moment series saved, request add_frequency_moments()")
        return self["input"][self._moment_section]["powers"]

    def _rows(self, first, second, power, physical):
        if self._moment_power(power) not in self._moment_powers():
            raise ValueError(f"frequency power {power} was not requested")
        s = self[self._moment_section]
        left = _components(self, first, section=self._moment_section, physical=physical)
        right = _components(self, first if second is None else second,
                                         section=self._moment_section, physical=physical)
        rows = s["moments"][str(int(power))]
        return dict(s, covariance=_expanded_rows(rows)), left, right

    def frequency_moment(self, first, power, second=None, *, momentum=(0,), per="site"):
        """Fourier sum as Series, or ComplexSeries for two explicit probes."""
        s, left, right = self._rows(first, second, power, False)
        q, divisor = _vec(momentum), _divisor(self, per)
        rows = _fourier_rows(s, left, right, q, 1)
        quad = self.get("arithmetic") == "quad"
        values = _moment_sum(rows, self.order, quad=quad, divisor=divisor)
        if not quad:
            values = [v/divisor for v in values]
        series = _series(self, values, f"M{power}", per)
        return _real(series) if second is None else series

    def frequency_moment_at(self, first, power, second=None, *, delta=(0,), connected=True):
        """Ordered real-space ComplexSeries. Translate the second operator in cells."""
        from . import ComplexSeries
        d = _check_delta(self, delta, connected)
        s, left, right = self._rows(first, second, power, True)
        rows = ((v, w) for r, v, w in _real_space_rows(s, left, right) if r == d)
        values = _moment_sum(rows, self.order)
        if power == 0 and not connected:
            def mean(weights):
                return _moment_sum(
                    ((s["means"][i][key], w) for (i, _), w in weights.items()
                     for key in ("coefficients", "residuals") if key in s["means"][i]),
                    self.order)
            a, b = mean(left), mean(right)
            values = [z + sum(a[k].conjugate()*b[n-k] for k in range(n+1))
                      for n, z in enumerate(values)]
        return ComplexSeries(values, variable=self._moment_variable, name=f"M{power}",
                             normalization="ordered pair without cell divisor")


def frequency_moments(result, first, second, momentum, per):
    s = result["frequency_moments"]
    q, divisor = _vec(momentum), _divisor(result, per)
    left = _components(result, first, section="frequency_moments")
    right = _components(result, second, section="frequency_moments")
    quad = result.get("arithmetic") == "quad"
    rows = _fourier_rows(s, left, right, q, 1 if quad else divisor, exact_quarters=quad)
    return _moment_sum(rows, result.order, quad=quad, divisor=divisor)


def frequency_correlation(result, first, second, delta, connected):
    from . import _complex_coefficient
    s = result["frequency_moments"]
    d = _check_delta(result, delta, connected)
    left = _components(result, first, section="frequency_moments", physical=True)
    right = _components(result, second, section="frequency_moments", physical=True)
    rows = ((v, w) for r, v, w in _real_space_rows(s, left, right) if r == d)
    values = _moment_sum(rows, result.order, quad=result.get("arithmetic") == "quad")
    if connected:
        return values

    def mean(weights):
        return sum(w * _complex_coefficient(s["means"][i]) for (i, _), w in weights.items())

    return (values[0] + mean(left).conjugate()*mean(right), *values[1:])


def correlation(result, first, second, delta, connected):
    from . import _native
    d = _check_delta(result, delta, connected)
    s = _ensure_static(result, [first, second], _ZERO)
    left = _components(result, first, physical=True)
    right = _components(result, second, physical=True)

    if not connected and isinstance(first, Integral) and isinstance(second, Integral):
        for row in s.get("correlations", ()):
            if (row["a"], row["b"], tuple(row["delta"])) == (first, second, d):
                if row.get("known_order", result.order) != result.order:
                    raise ValueError("invalid static series length")
                return tuple(_sum_rows([(row["coefficients"], 1)], result.order))

    rows = ((coeffs, w) for delta, coeffs, w in _real_space_rows(s, left, right) if delta == d)
    values = _sum_rows(rows, result.order)
    if connected:
        return tuple(values)
    if "means" not in s:
        raise ValueError("this result has no static component means")

    def mean(weights):
        def terms():
            for (i, _), weight in weights.items():
                row = s["means"][i]
                if row.get("known_order", result.order) != result.order:
                    raise ValueError("invalid static series length")
                yield row["coefficients"], weight
        return _sum_rows(terms(), result.order)
    return tuple(_native.static_correlation(mean(left), mean(right), values))



def _columns(result, op, names, saved, local):
    """Collect factors before visiting the potentially large transition tables."""
    coefficients = {}
    for channel, spin, _, weight in _selectors(result, op, "dynamics", names):
        columns = coefficients.setdefault(channel, {})
        for k, c in enumerate(saved[channel]["components"]):
            if spin is not None:
                if local and c["id"] != f"spin_{spin}":
                    continue
                if not local and c.get("site_index") != spin:
                    continue
            columns[k] = columns.get(k, 0.) + weight
    return coefficients


def response_data(result, probes, *, include_pairs=True, pair_key="two_particle"):
    """Form new transition amplitudes before diagonalization and pair interference."""
    if probes is None:
        return result._data
    if not isinstance(probes, Mapping) or not probes or "dynamics" not in result:
        raise ValueError("expected a nonempty probe mapping and saved dynamical amplitudes")
    from . import _complex_coefficient
    local = "local_schema" in result
    saved = result["dynamics"]["probes"]
    names = [p["name"] for p in saved]
    pairs = result.get(pair_key, {}).get("probes") if include_pairs else None
    if pairs is not None and [p["name"] for p in pairs] != names:
        raise ValueError("inconsistent saved pair probes")
    one, two = [], []
    for label, op in probes.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("each recombined probe needs a nonempty name")
        # Spin inputs have a fixed site + bond column layout. Local columns
        # carry individual centers and may differ even within a single block.
        components = [] if local else saved[0]["components"]
        tables = [{}, {}]
        for channel, weights in _columns(result, op, names, saved, local).items():
            source = saved[channel]
            if source.get("known_order", result.order) != result.order:
                raise ValueError("inconsistent saved transition order")
            ids = {}
            for k in weights:
                c = source["components"][k]
                if local:
                    ids[k] = len(components)
                    components.append(dict(c, index=len(components)))
                else:
                    if c != components[k]:
                        raise ValueError("inconsistent spin response component positions")
                    ids[k] = k
            for t, item in enumerate((source, pairs[channel] if pairs else None)):
                if item is None:
                    continue
                column, row, delta = (("component", "row", "displacement") if t
                                      else ("b", "a", "delta"))
                for entry in item["transition_amplitudes"]:
                    k = entry[column]
                    if not 0 <= k < len(source["components"]):
                        raise ValueError("invalid saved transition component")
                    if k not in ids or not weights[k]:
                        continue
                    weight = weights[k]
                    key = (entry[row], ids[k], tuple(entry[delta]))
                    if key not in tables[t]:
                        tables[t][key] = dict(entry, **{column: ids[k]},
                                              coefficients=[0j] * (result.order + 1))
                    target = tables[t][key]["coefficients"]
                    if len(entry["coefficients"]) != len(target):
                        raise ValueError("inconsistent transition order")
                    for n, z in enumerate(entry["coefficients"]):
                        target[n] += weight * _complex_coefficient(z)
        one.append(dict(name=label, components=components, known_order=result.order,
                        transition_amplitudes=list(tables[0].values())))
        if pairs:
            two.append(dict(name=label, transition_amplitudes=list(tables[1].values())))
    # These views are passed directly to the native spectral routines. The
    # original amplitudes and archived input stay untouched.
    data = dict(result._data, dynamics=dict(probes=one))
    data.pop("static_structure", None)
    if not include_pairs:
        data.pop(pair_key, None)
    if pairs:
        data[pair_key] = dict(result[pair_key], probes=two)
    return data


class _exact_spatial:
    """Exact ordered spin rows for zero-field thermal graphs.

    Mixed-axis expectations and one-point means vanish by pi rotations.
    Fourier sums with non-real phases use the numerical series readers.
    """
    def _read_exact_rows(self):
        from . import _canonical
        self._exact_rows = {}
        for key in ("static_structure", "spatial_susceptibilities", "thermal_frequency_moments",
                    "quantum_fisher_information"):
            if key not in self:
                continue
            data = self[key]
            last = self.order - int(key == "spatial_susceptibilities")
            if self.get("algorithm") != "abstract_graphs" or self["backend"] != "high_temperature":
                raise ValueError("unexpected rational correlation table")
            channels = data["channels"]
            count = len(data["components"])
            if len(set(channels)) != len(channels) or len(data["means"]) != count:
                raise ValueError("invalid exact channels")
            for item, mean in zip(data["components"], data["means"]):
                if (_order(item["channel"]) >= len(channels) or len(item["position"]) != 3
                        or mean["known_order"] != last or mean["coefficients"] != ["0"] * (last+1)):
                    raise ValueError("invalid exact component or spin mean")
                _vec(item["position"])
            if key == "thermal_frequency_moments":
                tables = data["moments"]
                if set(tables) != {str(k) for k in self._moment_powers()}:
                    raise ValueError("inconsistent saved frequency powers")
            else:
                tables = {None: data["covariance"]}
            for power, rows in tables.items():
                table = {}
                for row in rows:
                    i, j = _order(row["a"]), _order(row["b"])
                    d = _check_delta(self, row["delta"], True)
                    if (i >= count or j >= count or (i, j, d) in table or row["known_order"] != last
                            or len(row["coefficients"]) != last+1):
                        raise ValueError("invalid rational correlation row")
                    table[i, j, d] = tuple(map(_canonical, row["coefficients"]))
                for (i, j, d), values in table.items():
                    if values != table.get((j, i, tuple(-x for x in d))):
                        raise ValueError("nonreciprocal rational correlation")
                self._exact_rows[key, power] = table

    def _exact_components(self, section, op):
        from fractions import Fraction
        if section not in self:
            raise ValueError(f"no saved {section} for this calculation")
        if isinstance(op, Mapping):
            if not op:
                raise ValueError("empty operator combination")
            entries = op.items()
        else:
            entries = [(op, 1)]
        result, channels = {}, set()
        names = self[section]["channels"]
        for selector, value in entries:
            (_, weight), = self._source_terms({"w": value})
            indices = _components(self, selector, section=section)
            if isinstance(selector, (str, tuple)):
                name = selector[0] if isinstance(selector, tuple) else selector
                channels.add(channel_index(names, name))
            for i in indices:
                channels.add(self[section]["components"][i]["channel"])
                result[i] = result.get(i, Fraction()) + weight
        return result, channels

    def _exact_pairs(self, section, first, second, power=None):
        left, a = self._exact_components(section, first)
        right, b = self._exact_components(section, second)
        if section == "spatial_susceptibilities":
            saved = set(map(tuple, self[section]["pairs"]))
            if any((min(i, j), max(i, j)) not in saved for i in a for j in b):
                raise ValueError("missing spatial susceptibility for requested pair")
        if power is not None:
            power = str(self._moment_power(power))
            if (section, power) not in self._exact_rows:
                raise ValueError(f"frequency power {power} was not requested")
        for (i, j, d), values in self._exact_rows[section, power].items():
            if i in left and j in right:
                yield i, j, d, values, left[i] * right[j]

    def _project_exact(self, section, first, second, momentum, per, *, power=None, delta=None,
                       real=False):
        from fractions import Fraction
        from . import ExactSeries, _fraction_text
        last = self.order - int(section == "spatial_susceptibilities")
        divisor = _divisor(self, per)
        point = tuple(momentum)
        _vec(point)
        q = tuple(map(Fraction, point))
        result = [Fraction()] * (last + 1)
        complex_phase = False
        for i, j, d, row, weight in self._exact_pairs(section, first, second, power):
            if delta is not None and d != delta:
                continue
            components = self[section]["components"]
            a, b = components[i]["position"], components[j]["position"]
            turns = sum(x * (d[t] + Fraction(b[t]) - Fraction(a[t])) for t, x in enumerate(q)) % 1
            if not turns:
                phase = 1
            elif turns == Fraction(1, 2):
                phase = -1
            else:
                complex_phase = True
                phase = cmath.exp(2j * math.pi * float(turns))
            for n, c in enumerate(row):
                result[n] += c * weight / divisor * phase
        name = section if power is None else f"M{power}"
        if complex_phase:
            s = _series(self, result, name, per)
            return _real(s) if real else s
        return ExactSeries(name, dict(known_order=last, variable="beta", normalization=f"per {per}",
                                     coefficients=list(map(_fraction_text, result))))

    def covariance(self, first, second, *, momentum=(0,), per="site"):
        """Ordered equal-time covariance at a reciprocal-cell momentum.

        Real phase factors of +1 or -1 preserve the exact coefficients.
        Other phases give a numerical Fourier sum."""
        return self._project_exact("static_structure", first, second, momentum, per)

    def variance(self, name, *, momentum=(0,), per="site"):
        """Real diagonal covariance. Sign-only Fourier phases preserve exact arithmetic."""
        return self._project_exact("static_structure", name, name, momentum, per, real=True)

    def correlation(self, a, b, delta=(0,), *, connected=False):
        """Fraction coefficients for a and b with b translated by delta cells.

        The supported zero-field models have vanishing spin means, so
        connected and full spin pairs agree."""
        d = _check_delta(self, delta, connected)
        return self._project_exact("static_structure", a, b, (0,), "cell", delta=d).coefficients

    def connected_correlations(self, a, b):
        """Map each nonzero cell-displacement row to its tuple of Fraction coefficients."""
        from fractions import Fraction
        result = {}
        for _, _, d, row, w in self._exact_pairs("static_structure", a, b):
            values = result.setdefault(d, [Fraction()] * (self.order + 1))
            for n, c in enumerate(row):
                values[n] += c * w
        return {d: tuple(v) for d, v in sorted(result.items()) if any(v)}

    def susceptibility(self, first, second=None, *, momentum=None, per="site"):
        """Static Kubo response of two probes. Omit second for the diagonal.

        Nonzero momentum requires spatial response rows for this pair.
        Real sign phases preserve fractions. Other phases give a numerical sum."""
        if momentum is not None:
            q = tuple(momentum)
            _vec(q)
            if any(q):
                return self._project_exact("spatial_susceptibilities", first,
                                           first if second is None else second, q, per,
                                           real=second is None or first == second)
        return super().susceptibility(first, second, per=per)

    def susceptibility_at(self, first, second=None, *, delta=(0,)):
        """Read the exact Kubo series between components in two specified cells."""
        d = _check_delta(self, delta, True)
        return self._project_exact("spatial_susceptibilities", first,
                                   first if second is None else second, (0,), "cell", delta=d)

    def frequency_moment(self, first, power, second=None, *, momentum=(0,), per="site"):
        """Fourier transform a saved thermal moment of the requested power.

        Use frequency_moment_at for exact fractions at a fixed displacement."""
        return self._project_exact("thermal_frequency_moments", first,
                                   first if second is None else second, momentum, per,
                                   power=self._moment_power(power), real=second is None)

    def frequency_moment_at(self, first, power, second=None, *, delta=(0,), connected=True):
        """Exact thermal frequency moment with the second probe translated by delta cells."""
        d = _check_delta(self, delta, connected)
        return self._project_exact("thermal_frequency_moments", first,
                                   first if second is None else second, (0,), "cell",
                                   power=self._moment_power(power), delta=d)
