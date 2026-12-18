"""Unpolarized magnetic neutron weights in the laboratory Cartesian frame."""
from __future__ import annotations

from collections.abc import Mapping
from math import hypot

from .geometry import _cross, _unit, _vec
from .measurements import (_AXES, _cell, _divisor, _ensure_static, _number,
                           _spin_index, physical_spin, terms)


def _factor(value, magnitude):
    return _number(value(magnitude) if callable(value) else value)


def _axes(result, section, components, form_factor, magnitude):
    # Explicit axes already represent Cartesian moments. This also works
    # for arbitrary matrix sites, bond probes and inequivalent species.
    if components is not None:
        if isinstance(components, (str, Mapping)) or isinstance(form_factor, Mapping):
            raise ValueError("supply three lab components and one common form factor")
        axes = list(components)
        if len(axes) != 3:
            raise ValueError("expected three lab components in x, y, z order")
        f = _factor(form_factor, magnitude)
        return [{key: f*w for key, w in terms(op)} for op in axes]

    cfg = result["input"]
    model = cfg["model"]
    probes = cfg[section]["probes"]
    default_kind = "components" if "local_schema" in result else "spin"
    names = (result[section]["channels"] if section == "static_structure"
             else [p["name"] for p in result[section]["probes"]])
    for kind in ("moment", "spin"):
        labels = []
        for axis in _AXES:
            match = [names[i] for i, p in enumerate(probes) if p.get("kind", default_kind) == kind
                     and all(w == 1 for w in p.get("weights", ()))
                     and _vec(p.get("direction", (0, 0, 1))) == axis]
            if len(match) != 1:
                break
            labels.append(match[0])
        if len(labels) == 3:
            break
    else:
        raise ValueError("need three unweighted Cartesian moment or spin probes, "
                         "or explicit lab components=(x, y, z)")

    if kind == "moment" and not isinstance(form_factor, Mapping):
        f = _factor(form_factor, magnitude)
        return [{name: f} for name in labels]

    sites = [spin for site in model["sites"] for spin in site.get("spins", [site])]
    if isinstance(form_factor, Mapping):
        factors = {physical_spin(result, site)[0]: _factor(f, magnitude)
                   for site, f in form_factor.items()}
        if len(factors) != len(form_factor) or set(factors) != set(range(len(sites))):
            raise ValueError("give one form factor per physical spin")
    else:
        factors = [_factor(form_factor, magnitude)] * len(sites)
    axes = [{}, {}, {}]
    for i, site in enumerate(sites):
        # Saved moment probes already contain mu_b and the local g tensor.
        g = site.get("g", _AXES) if kind == "spin" else _AXES
        f = factors[i] * (model.get("mu_b", 1) if kind == "spin" else 1)
        for a in range(3):
            for b, name in enumerate(labels):
                axes[a][name, _spin_index(i)] = f*g[a][b]
    return axes


def _polarization(cell, q, direction):
    # Q includes the reciprocal lattice vector. Folding it would change both
    # polarization and the form factor. Only the origin needs an explicit limit.
    vector = cell.reciprocal_vector(q)
    magnitude = hypot(*vector)
    if magnitude:
        axis = _unit(vector)
    else:
        if direction is None:
            raise ValueError("at Q=0 supply a Cartesian limiting direction")
        axis = _unit(_vec(direction))
    u = _unit(_cross(axis, _AXES[min(range(3), key=lambda i: abs(axis[i]))]))
    return magnitude, (u, _cross(axis, u))


def _transverse(lab, vector):
    op = {}
    for component, factor in zip(lab, vector):
        for key, weight in component.items():
            op[key] = op.get(key, 0.) + factor*weight
    return op


def _project(tensor, polarization):
    from . import _complex_coefficient
    # Contract with I - Qhat Qhat^T, retaining the off-diagonal terms.
    u, v = polarization
    z = sum((u[i]*u[j] + v[i]*v[j]) * _complex_coefficient(tensor[i][j])
            for i in range(3) for j in range(3))
    if abs(z.imag) > 1e-10*(1+abs(z)):
        raise ValueError("non-real neutron intensity")
    return z.real


def _normalization(result, per):
    return (result.get("sites_per_cell") or 1) / _divisor(result, per)


def _dynamic_axes(result, components, form_factor, magnitude):
    if "dynamics" not in result:
        raise ValueError("neutron spectrum requires dynamical probes")
    return dict(zip("xyz", _axes(result, "dynamics", components, form_factor, magnitude)))


def intensity(result, momentum, components, form_factor, direction, per, sector):
    from . import Series
    if sector not in ("static", "one", "two"):
        raise ValueError("expected sector='static', 'one' or 'two'")
    q = _vec(momentum)
    factor = _normalization(result, per)
    magnitude, pol = _polarization(_cell(result), q, direction)
    if sector == "static":
        _ensure_static(result, [], q)
        lab = _axes(result, "static_structure", components, form_factor, magnitude)
        a, b = (result.variance(_transverse(lab, v), momentum=q, per=per) for v in pol)
        values, variable = (a + b).coefficients, a.variable
    else:
        ops = _dynamic_axes(result, components, form_factor, magnitude)
        points = (result.spectrum([q], probes=ops, at=0.) if sector == "one"
                  else result.pair_weight_series([q], probes=ops))
        values = [factor*_project(t, pol) for t in points[0]["total_tensor_series"]]
        variable = "lambda"
    return Series(values, variable=variable, name=f"neutron_{sector}", normalization=f"per {per}")


def _point(point, sector, scale, pol, per):
    def weight(tensor):
        return scale*_project(tensor, pol)

    if sector == "one":
        groups = [dict(energy=point["energies"][g["bands"][0]], bands=g["bands"],
                       multiplicity=len(g["bands"]), intensity=weight(g["summed_tensor"]))
                  for g in point["degenerate_groups"]]
        row = dict(q=point["q"], groups=groups, order=point["known_order"])
    else:
        response = point["response"]
        groups = [dict(energy=g["energy"], first=g["first"], multiplicity=g["multiplicity"],
                       intensity=weight(g["tensor"])) for g in response["groups"]]
        row = {k: v for k, v in point.items() if k != "response"}
        row["groups"] = groups
        if "frequencies" in response:
            row.update(frequencies=response["frequencies"], eta=response["eta"],
                       intensity=[weight(t) for t in response["structure_factor"]])
    row.update(sector=sector, at=point["lambda"], normalization=f"per {per}",
               integrated_intensity=sum(g["intensity"] for g in groups))
    return row


def spectrum(result, momenta, components, form_factor, direction, per, sector, options):
    if sector not in ("one", "two"):
        raise ValueError("expected sector='one' or 'two'")
    scale = _normalization(result, per)
    cell = _cell(result)
    qs = list(map(_vec, momenta))
    if not qs:
        raise ValueError("expected at least one momentum")
    geometry = [_polarization(cell, q, direction) for q in qs]
    evaluate = result.spectrum if sector == "one" else result.pair_spectrum
    # Batch the native diagonalizations. A common form factor can be applied
    # after interference. Species-dependent factors must enter the amplitudes.
    if isinstance(form_factor, Mapping) and any(map(callable, form_factor.values())):
        return [_point(evaluate([q], probes=_dynamic_axes(result, components, form_factor, mag),
                                **options)[0], sector, scale, pol, per)
                for q, (mag, pol) in zip(qs, geometry)]
    common = not isinstance(form_factor, Mapping)
    ops = _dynamic_axes(result, components, 1 if common else form_factor, 0.)
    factors = [abs(_factor(form_factor, mag))**2 if common else 1. for mag, _ in geometry]
    points = evaluate(qs, probes=ops, **options)
    return [_point(p, sector, scale*f, pol, per)
            for p, (_, pol), f in zip(points, geometry, factors, strict=True)]
