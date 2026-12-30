"""Linked-cluster expansions for quantum and classical magnets, backed by the native C++ engine.

Use nlce for thermal or ground-state cluster sums, renyi_entropy for
ground-state cuts, log_negativity for thermal cuts, quench_nlce for real-time evolution and
diagonal_ensemble_nlce for infinite-time averages on each cluster.

``run`` accepts Python mappings with physical spins and native CLI JSON files. Coefficients
multiply ordinary powers, never powers divided by factorials. The expansion
uses C++ long double by default. Optional quad calculations preserve
binary128 intermediates and round-trip data with Python float views. Optional rational runs expose fractions via ExactResult.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import copy, deepcopy
from decimal import Decimal
from fractions import Fraction
from functools import wraps
from importlib import resources
import cmath
import json
import math
import re
import warnings
from numbers import Integral, Real
from pathlib import Path

from . import _native, _quad, pairs, particles
from .model import Block, Model, _site_spins, _twice_spin, _order
from .polynomial import spin_components
from ._sequence import _sequence_methods, euler, euler_table, wynn, wynn_table
from ._classical import (classical_spin, classical_ising, classical_planar, classical_heisenberg,
                         as_classical, as_classical_ising, as_classical_planar,
                         as_classical_heisenberg)
from .geometry import unit_cell, neighbours, neighbour_classes
from .hamiltonian import model, spin_site, local_space, block, supercell
from .wrapping import cylinder
from .operators import spin, moment, onsite, operator, product, components, bond_operator, bond_energy
from .calculations import frequency_moments, high_temperature, high_field, ising, local_product
from .operators import cartesian_moments, cartesian_spins
from . import measurements as _measure, neutron as _neutron
from ._nlce import (NLCEPlan, NLCEResult, nlce, sites, bonds, cells, rectangles,
                    simplices, tiles, unit, units)
from ._nlce_states import (spin_product, product_state, quench_nlce, diagonal_ensemble_nlce,
                           renyi_entropy, log_negativity, QuenchResult, DiagonalEnsembleResult,
                           NLCEEntanglement, NLCELogNegativity)

__version__ = _native.__version__
has_spglib = _native.has_spglib
has_exact = _native.has_exact
has_quad = _native.has_quad
has_openmp = _native.has_openmp
has_xdiag = _native.has_xdiag
has_nlce_mkl = _native.has_nlce_mkl
has_nlce_cuda = _native.has_nlce_cuda
nlce_cuda_available = _native.nlce_cuda_available
spin_multipoles = _native.spin_multipoles
Pade = _native.Pade
DifferentialApproximant = _native.DifferentialApproximant
EntropyContinuation = _native.EntropyContinuation
__all__ = ["magnetic_moments", "spin_components", "spin_tensor", "spin_multipoles", "Block", "Model", "TwoParticle", "ExactResult", "ExactSeries", "has_exact", "has_quad", "has_openmp", "has_xdiag", "has_nlce_mkl", "has_nlce_cuda", "nlce_cuda_available", "run", "symmetry", "Result", "Series", "Pade", "DifferentialApproximant",
           "euler", "euler_table", "wynn", "wynn_table",
           "pade", "dlog_pade", "pade_table", "pade_analysis", "pade_residue", "differential_approximant", "ida_table",
           "load_example", "native_input", "example_names", "has_spglib", "__version__",
           "entropy_energy_series", "entropy_regularizer", "entropy_pade", "EntropyContinuation"]


__all__ += ["nlce", "NLCEPlan", "NLCEResult", "sites", "bonds", "cells", "rectangles",
            "simplices", "tiles", "unit", "units",
            "spin_product", "product_state", "quench_nlce", "diagonal_ensemble_nlce",
            "renyi_entropy", "log_negativity", "QuenchResult", "DiagonalEnsembleResult",
            "NLCEEntanglement", "NLCELogNegativity"]
__all__ += ["classical_spin", "classical_ising", "classical_planar", "classical_heisenberg",
            "as_classical", "as_classical_ising", "as_classical_planar", "as_classical_heisenberg"]
__all__ += ["cartesian_moments", "cartesian_spins",
            "ComplexSeries", "unit_cell", "neighbours", "neighbour_classes", "model", "spin_site", "local_space",
            "block", "supercell", "cylinder", "spin", "moment", "onsite", "operator", "product", "components",
            "bond_operator", "bond_energy", "frequency_moments", "high_temperature", "high_field", "ising", "local_product"]


def _accept_legacy_spin_tensor(fn):
    """Expose the physical-spin signature while honoring old doubled-spin calls."""
    @wraps(fn)
    def dispatch(*args, **kwargs):
        if "spin" in kwargs or not (args or "twice_spin" in kwargs):
            return fn(*args, **kwargs)
        warnings.warn("The legacy first argument of spin_tensor means 2S. "
                      "Use spin_tensor(spin=S, rank=..., q=...) for the physical spin.",
                      DeprecationWarning, stacklevel=2)
        return _native.spin_tensor(*args, **kwargs)
    return dispatch


@_accept_legacy_spin_tensor
def spin_tensor(*, spin, rank, q):
    """Return normalized T[rank,q] for a physical spin in descending m_z order.

    For spin 3/2 use spin_tensor(spin=1.5, rank=2, q=1). The deprecated
    first positional argument and twice_spin= still mean 2S.
    """
    return _native.spin_tensor(_twice_spin(spin), rank, q)


def magnetic_moments(*, weights=None, prefix="M"):
    """Three field derivatives with the model's mu_b and local g matrices.

    Weights are ordered by physical spin in the translation cell. Use a
    different prefix for each sublattice or staggered moment.
    """
    channels = []
    for i, axis in enumerate("xyz"):
        item = dict(name=prefix + axis, kind="moment", direction=[int(i == j) for j in range(3)])
        if weights is not None:
            item["weights"] = weights
        channels.append(item)
    return channels


def _json_default(value):
    if isinstance(value, (Fraction, Decimal)):
        return float(value)
    # NumPy is optional; arrays/scalars can still be supplied by its users.
    if isinstance(value, complex):
        return [value.real, value.imag]
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _dumps(value):
    return json.dumps(value, default=_json_default, allow_nan=False)


def _configuration(value):
    if isinstance(value, (str, Path)):
        with Path(value).open() as handle:
            value = json.load(handle)
    if not isinstance(value, Mapping):
        raise TypeError("configuration must be a mapping or a JSON file path")
    return deepcopy(dict(value))


def _exact_mapping(value):
    if isinstance(value, Mapping):
        return {k: _exact_mapping(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_exact_mapping(x) for x in value]
    if isinstance(value, Fraction):
        return f"{Decimal(value.numerator)}/{Decimal(value.denominator)}"
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("exact input requires finite decimals")
        return str(value)
    # JSON uses signed and unsigned 64-bit integers. Keep representable
    # counts numeric, including a full-width unsigned resource limit.
    if isinstance(value, Integral) and not -(2**63) <= int(value) < 2**64:
        return str(Decimal(int(value)))
    if hasattr(value, "tolist"):
        item = value.tolist()
        if type(item) is type(value):
            raise TypeError("unsupported NumPy scalar in exact input")
        return _exact_mapping(item)
    # Preserve floats in the DOM so the solver can reject physical floats
    # with an input path, while permitting numerical lattice coordinates.
    return value


def _native_request(config):
    _site_spins(config, native=True)
    if config.get("expansion", {}).get("arithmetic") == "rational":
        return _exact_mapping(config)
    return config


def native_input(configuration):
    """Return a JSON-ready copy of a Python request in the native CLI format.

    Converts physical spin values to integer 2S and handles fractions in
    rational requests. Use json.dumps(native_input(cfg)) to save an input.
    """
    if not isinstance(configuration, Mapping):
        raise TypeError("native_input expects a Python request mapping")
    cfg = _native_request(_configuration(configuration))
    if _quad.requested(cfg):
        return _quad.loads(_quad.dumps(cfg))
    return json.loads(_dumps(cfg))


def run(configuration, *, order=None, threads=None, symmetry=None, progress=None, arithmetic=None,
        wave_storage=None):
    """Compute a linked-cluster expansion from a request or JSON file.

    Ordinary series return Result or ExactResult. An NLCE request returns
    the corresponding plan or numerical result. Use Result.load(path)
    to reopen a saved calculation.

    In Python dictionaries specify a site's physical spin with spin=1 or
    spin=Fraction(3, 2). JSON files and saved results use the native format.
    Spin and moment probes use one common direction (default +z) and
    optional scalar weights per physical spin. For different axes on
    different sites, use kind="onsite" and one matrix per site or block.

    With arithmetic="double" NLCE uses binary64 dense diagonalization.
    With arithmetic="quad" the optional binary128 solver preserves all
    digits in saved series and spectra. Use Series.coefficients_decimal or
    Result.to_decimal_dict() for round-trip values. The default is floating.
    With arithmetic="rational" use exact physical values in mappings or
    supply a path to preserve decimal file literals. An ExactResult keeps
    every fraction, including known zeros. The input is copied.
    For local excitations, wave_storage="auto" selects per finite cluster.
    Use "dense" or "sparse" to force a representation.
    High-field spin pairs infer a conserved local axis only for a unique
    polarized vacuum. For an explicit choice set expansion.particle_grading
    to one "auto" or {"number": N} per site. N uses the physical descending
    m_z basis and has eigenvalues 0 through 2S. See docs/python/sectors.md.
    For a finite family selected by its unperturbed energy set
    expansion.isolated_pair = {"bare_energy": E} and supply expansion.momenta.
    Use result.isolated_pair_series() to read its grouped poles and weights.
    In the request's ``limits`` mapping, omit max_clusters or use None for
    memory-based inventory limits. A positive integer also caps the cluster
    count. The support budget is max_support_workspace_bytes.
    Overrides are saved in the result's ``input`` so a
    calculation remains reproducible. ``progress(size, count)`` is optional;
    counts describe enumerated cluster classes (Hilbert states for rectangles).
    C++ releases the GIL during the calculation. Model/backend limits and
    unsupported combinations raise exceptions, as they do in the CLI.
    """
    file = isinstance(configuration, (str, Path))
    config = {} if file else _configuration(configuration)
    if arithmetic is not None:
        if arithmetic not in ("floating", "quad", "rational", "double"):
            raise ValueError("arithmetic must be floating, quad, rational or double (NLCE)")
        config.setdefault("expansion", {})["arithmetic"] = arithmetic
    if order is not None:
        config.setdefault("expansion", {})["order"] = _order(order)
    if threads is not None:
        if _order(threads, "threads") < 1:
            raise ValueError("threads must be positive")
        config.setdefault("limits", {})["threads"] = int(threads)
    if wave_storage is not None:
        if wave_storage not in ("auto", "dense", "sparse"):
            raise ValueError("wave_storage must be auto, dense or sparse")
        limits = config.setdefault("limits", {})
        if file:
            limits["sparse_waves"] = None  # JSON merge patch deletes a legacy setting.
        else:
            limits.pop("sparse_waves", None)
        limits["wave_storage"] = wave_storage
    if symmetry is not None:
        if not isinstance(symmetry, bool):
            raise TypeError("symmetry must be bool or None")
        config.setdefault("symmetry", {})["enabled"] = symmetry
    if file:
        text = Path(configuration).read_text()
        data = _quad.load_result(_native.run_json(text, -1, progress, _dumps(config)))
    else:
        cfg = _native_request(config)
        if _quad.requested(cfg):
            data = _quad.call("run", cfg, progress=progress)
        else:
            data = json.loads(_native.run_json(_dumps(cfg), -1, progress))
    message = data.get("two_particle", data.get("isolated_pair", {})).get("grading_warning")
    if message:
        warnings.warn(message, UserWarning, stacklevel=2)
    result = _result(data)
    if isinstance(result, Result) and data.get("backend") == "high_temperature":
        result._live_thermal = True
    return result


def symmetry(configuration, *, internal=False):
    """Inspect lattice operations or the internal symmetries of a product reference."""
    if not isinstance(internal, bool):
        raise TypeError("internal must be a Boolean")
    cfg = _configuration(configuration)
    if not isinstance(configuration, (str, Path)):
        _site_spins(cfg, native=True)
    if _quad.requested(cfg):
        if isinstance(configuration, (str, Path)):
            cfg = Path(configuration).read_text()
        return _quad.call("internal-symmetry" if internal else "symmetry", cfg)
    inspect = _native.internal_symmetry_json if internal else _native.symmetry_json
    return json.loads(inspect(_dumps(cfg)))


def example_names():
    """Names of the packaged example configurations, without .json."""
    return sorted(p.name[:-5] for p in resources.files(__package__).joinpath("examples").iterdir()
                  if p.name.endswith(".json"))


def load_example(name, *, arithmetic=None):
    """Return an editable Python input with physical spins. No solver is run."""
    name = str(name).removesuffix(".json")
    if name not in example_names():
        raise ValueError(f"unknown example {name!r}; use example_names()")
    text = resources.files(__package__).joinpath("examples", name + ".json").read_text()
    if arithmetic == "rational":
        config = json.loads(text, parse_float=Decimal)
        config["expansion"]["arithmetic"] = arithmetic
    elif arithmetic == "quad":
        config = _quad.loads(text)
        config["expansion"]["arithmetic"] = arithmetic
    elif arithmetic in (None, "floating"):
        config = json.loads(text)
    else:
        raise ValueError("unknown arithmetic mode")
    return _site_spins(config, native=False)


class Series(_sequence_methods):
    """Ordinary Taylor coefficients with an explicit known truncation order.

    Arithmetic retains the common known order. A trailing zero is a known
    coefficient and is not dropped. Euler and Wynn operate on evaluated terms.
    """
    def __init__(self, coefficients, *, variable="x", normalization="", name=""):
        values = list(coefficients)
        if any(isinstance(x, _quad._Number) for x in values):
            self._tokens = tuple(x.token if isinstance(x, _quad._Number) else str(x) for x in values)
        self._series = _native.Series(values)
        self.variable = variable
        self.normalization = normalization
        self.name = name

    @classmethod
    def _from_entry(cls, entry, name):
        if entry["known_order"] != len(entry["coefficients"]) - 1:
            raise ValueError("saved series order and coefficient count disagree")
        return cls(entry["coefficients"], variable=entry["variable"],
                   normalization=entry["normalization"], name=name)

    @classmethod
    def _from_native(cls, native, source=None, *, variable=None, normalization="", name=""):
        obj = cls.__new__(cls)
        obj._series = native
        obj.variable = variable if variable is not None else source.variable
        obj.normalization = normalization
        obj.name = name
        return obj

    @property
    def coefficients(self):
        """Floating coefficients from power zero through the known order, including zeros."""
        return tuple(self._series.coefficients)

    @property
    def coefficients_decimal(self):
        """Round-trip Decimal coefficients for a quad solver series.

        Ordinary numerical analysis operations use the standard Series
        view and do not retain the original solver tokens.
        """
        if not hasattr(self, "_tokens"):
            raise ValueError("no original quad coefficients on this series")
        return tuple(map(Decimal, self._tokens))

    @property
    def coefficients_hex(self):
        """Hex encodings of the analysis view. For quad use coefficients_decimal."""
        return tuple(self._series.coefficients_hex)

    @property
    def order(self):
        """Last known power, including any trailing zero coefficients."""
        return self._series.order

    def __repr__(self):
        return f"Series(order={self.order}, variable={self.variable!r}, coefficients={self.coefficients!r})"

    def evaluate(self, x):
        """Evaluate the truncated polynomial at a scalar or iterable of values."""
        if isinstance(x, Real):
            if not math.isfinite(x):
                raise ValueError("evaluation point must be finite")
            return self._series.evaluate(float(x))
        return [self.evaluate(value) for value in x]

    __call__ = evaluate

    def truncate(self, order):
        """Return the series through order. Raising the known order is an error."""
        order = _order(order)
        if order > self.order:
            raise ValueError("cannot invent coefficients beyond the known order")
        return self._from_native(self._series.truncate(order), self,
                                 normalization=self.normalization, name=self.name)

    def derivative(self):
        """Differentiate term by term. Each nonconstant term loses one power."""
        return self._from_native(self._series.derivative(), self)

    def integral(self, constant=0):
        """Integrate term by term with the specified constant of integration."""
        return self._from_native(self._series.integral(constant), self)

    def shifted(self, powers):
        """Multiply by x**powers. Negative shifts require zero discarded coefficients."""
        if isinstance(powers, bool) or not isinstance(powers, Integral):
            raise ValueError("powers must be an integer")
        return self._from_native(self._series.shifted(int(powers)), self)

    def reciprocal(self):
        """Expand 1/self about zero. The constant coefficient must be nonzero."""
        return self._from_native(self._series.reciprocal(), self)

    def logarithm(self):
        """Expand the natural logarithm about a positive constant coefficient."""
        return self._from_native(self._series.logarithm(), self)

    def power(self, exponent):
        """Expand a real power about a positive constant coefficient."""
        return self._from_native(self._series.power(exponent), self)

    __pow__ = power

    def compose(self, inner):
        """Substitute the zero-constant Series inner and keep its variable."""
        if not isinstance(inner, Series):
            raise TypeError("inner must be a Series with zero constant")
        return self._from_native(self._series.compose(inner._series), inner)

    def reversion(self):
        """Find the inverse under composition. Requires s(0)=0 and s'(0) nonzero."""
        return self._from_native(self._series.reversion(), self)

    def _other(self, other):
        if isinstance(other, Real):
            return _native.Series([other] + [0] * self.order)
        if not isinstance(other, Series):
            raise TypeError("series arithmetic requires a Series or a real scalar")
        if self.variable != other.variable:
            raise ValueError("series variables differ")
        return other._series

    def __add__(self, other):
        return self._from_native(self._series.add(self._other(other)), self)
    __radd__ = __add__

    def __sub__(self, other):
        return self._from_native(self._series.subtract(self._other(other)), self)

    def __rsub__(self, other):
        return -self + other

    def __neg__(self):
        return self._from_native(self._series.scale(-1), self)

    def __mul__(self, other):
        return self._from_native(self._series.multiply(self._other(other)), self)
    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._from_native(self._series.divide(self._other(other)), self)

    def __rtruediv__(self, other):
        return self.reciprocal() * other

    def pade(self, numerator_order, denominator_order):
        """Fit P/Q with the given degrees. See glc.pade for the coefficient convention."""
        return pade(self, numerator_order, denominator_order)

    def dlog_pade(self, numerator_order, denominator_order):
        """Fit the logarithmic derivative f'/f. Its simple-pole residue gives the exponent."""
        return dlog_pade(self, numerator_order, denominator_order)

    def pade_table(self, **kwargs):
        """Tabulate fits, poles and evaluation flags. See glc.pade_table for options."""
        return pade_table(self, **kwargs)

    def pade_analysis(self, **kwargs):
        """Compare pole positions and residues across fits. See glc.pade_analysis."""
        return pade_analysis(self, **kwargs)

    def ida_table(self, **kwargs):
        """Compare differential approximants. See glc.ida_table for options."""
        return ida_table(self, **kwargs)

    def differential_approximant(self, p_order, q_order, r_order):
        """Fit P f' + Q f = R with the requested polynomial degrees."""
        return differential_approximant(self, p_order, q_order, r_order)


def _series(value):
    if isinstance(value, ExactSeries):
        raise TypeError("use to_numeric() before numerical analysis")
    return value._series if isinstance(value, Series) else _native.Series(list(value))


def pade(coefficients, numerator_order, denominator_order):
    """Fit a Padé approximant P/Q to a Series or ascending Taylor coefficients.

    Degrees m and n require powers through m+n. Inspect the returned Pade
    with pole_diagnostics() before using evaluate(x). For a comparison over
    degrees and input orders, use pade_analysis.
    """
    return _native.pade(_series(coefficients), _order(numerator_order), _order(denominator_order))


def dlog_pade(coefficients, numerator_order, denominator_order):
    """Fit f'/f; evaluate returns its logarithmic derivative, not f itself."""
    return _native.dlog_pade(_series(coefficients), _order(numerator_order), _order(denominator_order))


def differential_approximant(coefficients, p_order, q_order, r_order):
    """Fit P f' + Q f = R; evaluate integrates from f(0)."""
    return _native.differential_approximant(_series(coefficients), _order(p_order),
                                           _order(q_order), _order(r_order))


def _complex_coefficient(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2 or
            any(type(x) not in (float, int, _quad._Number) or not math.isfinite(x) for x in value)):
        raise ValueError("expected a finite [real, imaginary] pair")
    return complex(*value)


def ida_table(coefficients, *, at=1.0, max_degree=3):
    """Full-order near-diagonal integrated differential approximants.

    Use the same degree choices, integration and rejection reasons as the
    CLI ida-table command. The table may have no rows for a low degree cap.
    """
    degree = _order(max_degree, "max_degree")
    if not 1 <= degree <= 12:
        raise ValueError("IDA maximum degree must be 1..12")
    name = coefficients.name if isinstance(coefficients, Series) else ""
    return json.loads(_native.ida_table_json(_series(coefficients), at, degree, name))


def pade_residue(fit, pole):
    """Signed complex residue at a simple pole of a Padé or Dlog Padé fit.

    Pass a Pade instance and a complex pole, or a pade_table row and a
    [real, imaginary] pair. Dlog's separate origin term is included at zero.
    No pole selection, exponent sign change or physical filtering is applied.
    """
    if isinstance(fit, Pade):
        p, q = fit.numerator, fit.denominator
        origin = fit.origin_power if fit.is_dlog else 0
    elif isinstance(fit, Mapping):
        p, q = fit.get("numerator"), fit.get("denominator")
        origin = fit.get("origin_power", 0) if fit.get("dlog") else 0
        if not p or not q:
            raise ValueError("Padé row has no fitted polynomials")
    else:
        raise TypeError("fit must be a Pade or a pade_table row")
    z = _complex_coefficient(pole) if isinstance(pole, (list, tuple)) else complex(pole)
    if not cmath.isfinite(z):
        raise ValueError("pole must be finite")
    if z == 0 and origin:
        return complex(origin)

    # Horner evaluation of Q, Q' and the scale of Q at the supplied root.
    value = derivative = 0j
    scale = 0.0
    for c in reversed(q):
        derivative = derivative * z + value
        value = value * z + c
        scale = scale * abs(z) + abs(c)
    if not math.isfinite(scale) or not cmath.isfinite(derivative):
        raise ValueError("nonfinite Padé denominator or derivative")
    if abs(value) > 1e-9 * scale:
        raise ValueError("point is not a root of the Padé denominator")
    # A multiple root can appear as a cluster of nearby numerical roots.
    if abs(z * derivative) <= 8 * math.sqrt(math.ulp(1.0)) * scale:
        raise ValueError("multiple or poorly resolved Padé pole")
    numerator = 0j
    for c in reversed(p):
        numerator = numerator * z + c
    residue = numerator / derivative
    if not cmath.isfinite(residue):
        raise ValueError("nonfinite Padé residue")
    return residue


def pade_analysis(coefficients, *, dlog=False, max_degree=6, min_order=0,
                  positive=False, interval=None, residue_sign=0, exclude_defective=True,
                  min_fits=3, min_orders=2, match_tolerance=0.03, x_scale=None,
                  f_scale=None, real_tolerance=1e-9, cancellation_tolerance=1e-6,
                  residue_tolerance=1e-6):
    """Compare near-diagonal Padé poles across degrees and input orders.

    The result exposes approximants, poles, rejected poles, branches and
    consensus. A stable branch reaches the highest successful order and
    agrees in position within match_tolerance across min_fits and min_orders.
    Multiple stable branches give an ambiguous consensus. Check residue_spread
    and by_order separately before inferring an exponent.

    positive, the closed interval and residue_sign (+1 or -1) restrict the
    search to real poles. A near cancellation normally excludes a pole.
    Small residues alone are warnings. The same filters and scale options
    apply to fit.pole_diagnostics() and fit.select_pole().
    """
    return _native.pade_analysis(
        _series(coefficients), dlog=dlog, max_degree=max_degree, min_order=min_order,
        positive=positive, interval=interval, residue_sign=residue_sign,
        exclude_defective=exclude_defective, min_fits=min_fits, min_orders=min_orders,
        match_tolerance=match_tolerance, x_scale=x_scale, f_scale=f_scale,
        real_tolerance=real_tolerance, cancellation_tolerance=cancellation_tolerance,
        residue_tolerance=residue_tolerance)


def _pade_row(s, m, n, at, dlog):
    row = {"m": m, "n": n}
    try:
        fit = (_native.dlog_pade if dlog else _native.pade)(s, m, n)
        row.update(status="fit", numerator=fit.numerator, denominator=fit.denominator,
                   poles=[[z.real,z.imag] for z in fit.poles],
                   zeros=[[z.real,z.imag] for z in fit.zeros],
                   reciprocal_condition=fit.reciprocal_condition,
                   near_pole_zero_cancellations=fit.near_cancellations,
                   dlog=fit.is_dlog, origin_power=fit.origin_power)
        if at is not None:
            interval_pole = any(abs(z.imag) <= 1e-9*abs(z) and
                                z.real*at > 0 and abs(z.real) <= abs(at) for z in fit.poles)
            value = fit.evaluate(float(at))
            allowed = (not interval_pole and fit.near_cancellations == 0 and
                       fit.reciprocal_condition > 1e-12 and math.isfinite(value))
            row.update(value=value, pole_between_origin_and_evaluation=interval_pole,
                       eligible=allowed)
    except (ValueError, RuntimeError) as exc:
        row.update(status="rejected", reason=str(exc))
    return row


def pade_table(coefficients, *, at=None, max_degree=6, dlog=False):
    """Near-diagonal Padé table with explicit poles, failures and fit eligibility.

    The eligible range excludes intervening real poles, near pole-zero
    cancellations and reciprocal condition <=1e-12. It is a spread among fits,
    not a statistical uncertainty or proof of physical convergence.
    """
    max_degree = _order(max_degree, "max_degree")
    if not 1 <= max_degree <= 64:
        raise ValueError("max_degree must be in 1..64")
    if at is not None and not math.isfinite(at):
        raise ValueError("evaluation point must be finite")
    s = _series(coefficients)
    available = s.order
    if dlog:
        available -= _native._dlog_origin(s, 2 * max_degree) + 1
    items, eligible = [], []
    for n in range(1, max_degree + 1):
        for m in range(max_degree + 1):
            if m+n > available or abs(m-n) > 2:
                continue
            row = _pade_row(s, m, n, at, dlog)
            if row.get("eligible"):
                eligible.append(row["value"])
            items.append(row)
    output = {"dlog": dlog, "approximants": items}
    if at is not None:
        output.update(evaluation_point=at, eligible_fits=len(eligible),
                      comparison_note="Eligible fit spread is not a statistical uncertainty.")
        if eligible:
            output["eligible_value_range"] = [min(eligible), max(eligible)]
    return output


class TwoParticle:
    """Real-space irreducible pair interaction in the unordered pair basis.

    Keys are (row, column, displacement). Each pair type is (a, b, relative),
    with the second site's cell relative to the first. Displacement is the
    column anchor minus the row anchor. Values are tuples in increasing order.
    Entries absent from the sparse table vanish through the reported order.
    A pair (a, a, (0, 0, 0)) is a normalized local double for spin >= 1.
    For high-field spin pairs, particle_grading gives the site frames by
    grade. It is empty for older results. Inspect grading_warning whenever
    assigning an explicit local number operator.
    """

    def __init__(self, data, *, _coupled=False):
        try:
            self._decode(data, _coupled)
        except (KeyError, TypeError, IndexError, OverflowError) as error:
            raise ValueError("malformed two-particle result") from error

    def _decode(self, data, coupled):
        from types import MappingProxyType

        block = data["coupled" if coupled else "two_particle"]
        self.order = block["known_order"]
        spins = [s.get("twice_spin", 1) for s in data["input"]["model"]["sites"]]
        if not spins or any(type(s) is not int or not 1 <= s <= 100 for s in spins):
            raise ValueError("invalid spin in two-particle result")
        local = "local_schema" in data
        self.particle_grading = tuple(MappingProxyType(row) for row in block.get("particle_grading", []))
        self.grading_warning = block.get("grading_warning")
        if self.particle_grading and (len(self.particle_grading) != len(spins)
                                      or data["backend"] != "high_field"):
            raise ValueError("inconsistent particle grading")
        self.double_occupancy = not local and any(s > 1 for s in spins)
        if local:
            if data["local_schema"] != 1 or len(data["local_frames"]) != len(spins):
                raise ValueError("invalid saved block layout")
            expected = []
            for a, frame in enumerate(data["local_frames"]):
                levels = frame["retained"]
                if (type(frame["dimension"]) is not int or frame["dimension"] < 2
                        or not isinstance(levels, list) or levels != sorted(set(levels))
                        or any(type(l) is not int or not 1 <= l < frame["dimension"] for l in levels)):
                    raise ValueError("invalid local excitation levels")
                for level in levels:
                    expected.append({"index": len(expected), "site_index": a, "local_level": level})
            statistics = "flavored_hard_core"
        else:
            expected = [{"index": i, "site_index": i, "local_level": 1} for i in range(len(spins))]
            statistics = "normalized_spin_deviations" if self.double_occupancy else "unordered_hard_core"
        sites = len(expected)
        self.flavor_blocks = tuple(x["site_index"] for x in expected)
        schema = 3 if local else 2 if self.double_occupancy else 1
        if (not sites or not isinstance(block["pair_types"], list) or not isinstance(block["interaction"], list)
                or type(block["schema_version"]) is not int or block["schema_version"] != schema
                or block["gauge"] != ("centered_polar" if coupled else "PCAT") or
                block["statistics"] != statistics or block["variable"] != "lambda" or
                type(self.order) is not int or self.order < 0 or self.order != data["computed_order"] or
                (not local and data["backend"] not in ("high_field", "ising")) or
                data["backend"] != ("local_product" if local else block.get("reference", "high_field")) or
                data["excitation_flavors"] != expected):
            raise ValueError("inconsistent two-particle metadata")

        def cell(vector):
            if len(vector) != 3 or any(type(i) is not int for i in vector):
                raise ValueError("invalid pair translation")
            return tuple(vector)

        def index(i, size):
            if type(i) is not int or not 0 <= i < size:
                raise ValueError("invalid pair index")
            return i

        types = []
        for entry in block["pair_types"]:
            a, b = index(entry["a"], sites), index(entry["b"], sites)
            relative = cell(entry["relative"])
            if ((relative, b) < ((0, 0, 0), a) or
                    (relative == (0, 0, 0) and self.flavor_blocks[a] == self.flavor_blocks[b]
                     and (local or spins[a] == 1))):
                raise ValueError("unordered pair or forbidden double occupation")
            types.append((a, b, relative))
        if len(set(types)) != len(types):
            raise ValueError("duplicate pair type")
        self.pair_types = tuple(types)
        table = {}
        for entry in block["interaction"]:
            row = types[index(entry["row"], len(types))]
            column = types[index(entry["column"], len(types))]
            key = row, column, cell(entry["displacement"])
            if key in table:
                raise ValueError("duplicate pair interaction")
            if len(entry["coefficients"]) != self.order + 1:
                raise ValueError("inconsistent pair interaction order")
            table[key] = tuple(_complex_coefficient(z) for z in entry["coefficients"])
        for (row, col, delta), values in table.items():
            reverse = table.get((col, row, tuple(-x for x in delta)))
            if reverse is None or any(abs(a - b.conjugate()) > 1e-9 * (1 + abs(a))
                                      for a, b in zip(values, reverse)):
                raise ValueError("non-Hermitian pair interaction")
        self.interaction = MappingProxyType(table)
        probes = block.get("probes", [])
        single = data.get("dynamics", {}).get("probes", [])
        if (not isinstance(probes, list) or len(probes) != len(single)
                or ("probes" in block and not probes)):
            raise ValueError("inconsistent pair probes")
        channels = []
        for probe, one in zip(probes, single):
            components = len(one["components"])
            if (one["name"] != probe["name"] or not isinstance(probe["name"], str)
                    or (not local and components != sites + len(data["input"]["model"].get("bonds", [])))
                    or not isinstance(probe["transition_amplitudes"], list)):
                raise ValueError("invalid pair probe metadata")
            amplitudes = {}
            for entry in probe["transition_amplitudes"]:
                row = types[index(entry["row"], len(types))]
                key = row, index(entry["component"], components), cell(entry["displacement"])
                if key in amplitudes or len(entry["coefficients"]) != self.order + 1:
                    raise ValueError("duplicate or inconsistent pair transition")
                amplitudes[key] = tuple(_complex_coefficient(z) for z in entry["coefficients"])
            channels.append(MappingProxyType(amplitudes))
        self.probes = tuple(p["name"] for p in probes)
        self.transitions = tuple(channels)


class ComplexSeries(_sequence_methods):
    """Ordered covariances with real and imaginary Series for extrapolation."""
    def __init__(self, coefficients, *, variable="x", normalization="", name=""):
        self.coefficients = tuple(complex(z) for z in coefficients)
        self.variable, self.normalization, self.name = variable, normalization, name
        self.order = len(self.coefficients) - 1
        self.real = Series((z.real for z in self.coefficients), variable=variable,
                           normalization=normalization, name=f"Re({name})")
        self.imag = Series((z.imag for z in self.coefficients), variable=variable,
                           normalization=normalization, name=f"Im({name})")

    def evaluate(self, x):
        """Evaluate real and imaginary parts at a real argument or iterable of arguments."""
        if isinstance(x, Real):
            return complex(self.real(x), self.imag(x))
        return [self.evaluate(t) for t in x]

    __call__ = evaluate

    def truncate(self, order):
        """Return complex coefficients through a lower or equal order as a ComplexSeries."""
        order = _order(order)
        if order > self.order:
            raise ValueError("cannot invent coefficients beyond the known order")
        return ComplexSeries(self.coefficients[:order+1], variable=self.variable,
                             normalization=self.normalization, name=self.name)


class Result(_measure._moment_series, Mapping):
    """The complete, serializable C++ result with named-series conveniences."""
    def __init__(self, data):
        self._data = dict(data)
        if "experimental" in data:
            if data["experimental"] == "strong_coupling_v1":
                raise ValueError("use glc.experimental.StrongCouplingResult.load for strong coupling")
            if data["experimental"] == "thermal_renyi_v1":
                raise ValueError("use glc.experimental.ThermalRenyiResult.load for mutual information")
            if data["experimental"] == "renyi_v1":
                raise ValueError("use glc.experimental.RenyiResult.load for Rényi entropy")
            if data["experimental"] == "ground_moments_v1":
                raise ValueError("use glc.experimental.GroundMomentsResult.load for ground moments")
            raise ValueError("use glc.experimental.CoupledResult.load for a coupled calculation")
        if "computed_order" not in data or "series" not in data:
            raise ValueError("not a linked-cluster result")
        self.two_particle = TwoParticle(data) if "two_particle" in data else None

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __repr__(self):
        return f"Result(model={self._data.get('model')!r}, order={self.order}, series={len(self.series_names)})"

    def describe(self):
        """Summarize saved measurements, known powers and analysis methods.

        Reads metadata only, even for a live thermal result with deferred
        equal-time measurements. Use series_names for the full key list.
        """
        data = self._data
        cfg = data.get("input", {})
        exp = cfg.get("expansion", {})
        kind = data.get("backend", exp.get("kind", "unknown expansion"))
        arithmetic = data.get("arithmetic", "floating")
        algorithm = data.get("algorithm", exp.get("algorithm"))
        header = [kind, arithmetic, f"order {self.order}"]
        if "classical" in data:
            header.append("classical " + data["classical"]["kernel"])
        if "local_schema" in data:
            header.append("local basis")
        if algorithm:
            header.append(algorithm)
        lines = [data.get("model", "unnamed model"), "   ".join(header)]
        if "sites_per_cell" in data:
            lines.append(f"physical spins per cell: {data['sites_per_cell']}")
        if hasattr(self, "_site_map"):
            lines.append("physical site map: available via site_map()")

        groups = {}
        for name, entry in data["series"].items():
            key = (entry.get("variable", "?"), entry.get("known_order", "?"))
            groups.setdefault(key, []).append(name)
        for (variable, order), names in groups.items():
            keys = ", ".join(names[:4])
            if len(names) > 4:
                keys += f", ... ({len(names)} keys, see series_names)"
            lines.append(f"{variable} order {order}: {keys}")

        methods = ["series"] if groups else []
        for key, method in (("heat_capacity_over_kB", "heat_capacity"),
                            ("entropy_over_kB", "entropy"), ("log_partition", "log_partition")):
            if any(f"{key}_per_{per}" in data["series"] for per in ("cell", "site")):
                methods.append(method)
        if "quantum_fisher_information" in data:
            lines.append("QFI generators " + ", ".join(data["quantum_fisher_information"]["channels"]))
            methods.extend(("qfi", "qfi_at"))
        if "thermal_frequency_moments" in data:
            lines.append("frequency powers in beta series: " + ", ".join(map(str, self._moment_powers())))
            methods.extend(("frequency_moment", "frequency_moment_at"))
        if "frequency_moments" in data:
            lines.append("frequency probes: " + ", ".join(data["frequency_moments"]["channels"]))
            methods.extend(("frequency_moments", "frequency_correlation"))
        if self.observable_names:
            lines.append("observables: " + ", ".join(self.observable_names))
            methods.append("expectation")
            if kind == "high_temperature":
                selected = data.get("thermal_response", {}).get("selected_susceptibilities")
                if selected is not None:
                    lines.append(f"selected susceptibilities: {len(selected)}")
                if selected is None or selected:
                    methods.append("susceptibility")
                if "spatial_susceptibilities" in data:
                    spatial = data["spatial_susceptibilities"]
                    lines.append(f"spatial susceptibilities: {len(spatial['pairs'])}")
                if ("static_structure" not in data and arithmetic != "rational"
                        and getattr(self, "_live_thermal", False)):
                    lines.append("equal-time data absent (covariance would run an extra calculation)")
        elif "observable" in cfg:
            lines.append("unnamed observable: use series()")
        if "static_response" in cfg:
            lines.append("static response: " + cfg["static_response"].get("kind", "field"))
            methods.append("static_response")
        if "static_structure" in data:
            lines.append("equal-time channels: " + ", ".join(data["static_structure"]["channels"]))
            methods.extend(("static_structure_factor", "variance", "covariance",
                            "correlation", "connected_correlations"))
        if data.get("hopping"):
            flavors = len(data.get("excitation_flavors", ()))
            label = "one-particle hopping"
            if flavors:
                label += f" ({flavors} flavor{'s' if flavors > 1 else ''})"
            lines.append(label)
            methods.extend(("spectrum", "band_branches", "branches"))
            if flavors == 1:
                methods.append("band_series")
            elif arithmetic == "rational":
                lines.append("band_series requires equal diagonal bands and rational cosine phases")
        for section, label in (("dynamics", "dynamical"), ("two_particle", "two-particle"),
                               ("isolated_pair", "isolated pair")):
            if section not in data:
                continue
            info = data[section]
            probes = [p["name"] for p in info.get("probes", [])]
            if "known_order" in info:
                label += f" order {info['known_order']}"
            if probes:
                label += " probes: " + ", ".join(probes)
            lines.append(label)
            if section == "dynamics" and info.get("momenta"):
                methods.append("one_particle_weight")
            if section == "two_particle":
                methods.extend(("pair_spectrum", "pair_bound_series"))
                if probes:
                    methods.append("pair_weight_series")
            elif section == "isolated_pair":
                methods.append("isolated_pair_series")
        if methods:
            lines.append("analysis: " + ", ".join(methods))
        return "\n".join(lines)

    @property
    def coefficients_hex(self):
        """Hexadecimal coefficient tuples by series name, at each series' known order.

        These encode the stored floating values, including any JSON rounding.
        For a single series use result.series(name).coefficients_hex.
        """
        return {name: self.series(name).coefficients_hex for name in self.series_names}

    @property
    def order(self):
        """Computed expansion order. Check series(name).order for an individual measurement."""
        return self._data["computed_order"]

    @property
    def series_names(self):
        """Tuple of available scalar keys accepted by series(name)."""
        return tuple(self._data["series"])

    def series(self, name):
        """Read a named Series with its variable, normalization and own known order."""
        if "coefficient_encoding" in self._data or self._data.get("arithmetic") == "rational":
            raise ValueError("use ExactResult for encoded coefficients")
        return Series._from_entry(self._data["series"][name], name)

    @property
    def energy(self):
        """Energy per physical spin. Use energy_per_cell for raw local systems."""
        if "energy_per_site" not in self.series_names:
            raise ValueError("physical spin count unavailable, use energy_per_cell")
        return self.series("energy_per_site")

    @property
    def energy_per_cell(self):
        """Energy series per translation cell, including models with no physical spin count."""
        return self.series("energy_per_cell")

    def heat_capacity(self, *, per="site"):
        """Return the high-temperature series for C/k_B per spin site or cell."""
        return self._thermal_series("heat_capacity_over_kB", per)

    def entropy(self, *, per="site"):
        """Return the high-temperature series for S/k_B per spin site or cell."""
        return self._thermal_series("entropy_over_kB", per)

    def log_partition(self, *, per="site"):
        """Return the high-temperature series for ln Z per spin site or cell."""
        return self._thermal_series("log_partition", per)

    @property
    def observable_names(self):
        """Names attached to the saved source or named thermal sources."""
        if "thermal_response" in self._data:
            return tuple(self._data["thermal_response"]["names"])
        name = self._data.get("input", {}).get("observable", {}).get("name")
        return (name,) if name else ()

    def _thermal_index(self, name):
        if name not in self.observable_names:
            raise KeyError(f"unknown thermal observable {name!r}")
        return self.observable_names.index(name)

    def _thermal_series(self, key, per):
        if per not in ("site", "cell"):
            raise ValueError("per must be 'site' or 'cell'")
        if per == "site" and "sites_per_cell" not in self._data:
            raise ValueError("physical spin count is unspecified, use per='cell'")
        name = f"{key}_per_{per}"
        if name not in self._data["series"]:
            raise ValueError(f"no saved {name} series in this result")
        return self.series(name)

    _source_terms = staticmethod(_measure.real_terms)

    @staticmethod
    def _source_sum(name, per, weighted):
        value = sum(w * series for w, series in weighted)
        value.name, value.normalization = name, f"per {per}"
        return value

    def expectation(self, name, *, per="site"):
        """Expectation of a named source or a real linear combination."""
        if isinstance(name, Mapping):
            weighted = ((w, self.expectation(key, per=per)) for key, w in self._source_terms(name))
            return self._source_sum("expectation", per, weighted)
        i = self._thermal_index(name)
        if "thermal_response" not in self._data:
            return self._thermal_series("observable", per)
        return self._thermal_series(self["thermal_response"]["expectation_keys"][i], per)

    def susceptibility(self, first, second=None, *, momentum=None, per="site"):
        """Static d<Q_first>/ds_second for H - sum(s_i Q_i).

        For nonzero momentum in reciprocal lattice units first request
        add_susceptibility(first, second, spatial=True). Return a real Series
        for a diagonal channel and a ComplexSeries for a mixed spatial pair.
        Omitted and explicit zero momentum both use the saved uniform series.
        """
        if momentum is not None:
            q = _measure._vec(momentum)
            if any(q):
                return _measure.spatial_susceptibility(self, first, second, q, per)
        if isinstance(first, Mapping) or isinstance(second, Mapping):
            left = tuple(self._source_terms(first))
            right = left if second is None else tuple(self._source_terms(second))
            weighted = ((w*v, self.susceptibility(a, b, per=per))
                        for a, w in left for b, v in right)
            return self._source_sum("susceptibility", per, weighted)
        i = self._thermal_index(first)
        j = i if second is None else self._thermal_index(second)
        if "thermal_response" not in self._data:
            if self._data["input"]["expansion"]["kind"] != "high_temperature":
                raise ValueError("susceptibility requires a thermal source")
            return self._thermal_series("susceptibility", per)
        response = self["thermal_response"]
        if "selected_susceptibilities" in response:
            if i > j:
                i, j = j, i
            for a, b, key in response["selected_susceptibilities"]:
                if (a, b) == (i, j):
                    return self._thermal_series(key, per)
            raise ValueError(f"susceptibility of {first!r} and {second or first!r} was not requested")
        return self._thermal_series(response["susceptibility_keys"][i][j], per)

    def susceptibility_at(self, first, second=None, *, delta=(0,)):
        """Connected Kubo series for a pair in two cells, without a cell divisor.

        Request the spatial susceptibility of both channels before running.
        Supply a channel name, (name, site), component index or linear combination.
        """
        return _measure.susceptibility_at(self, first, second, delta)

    def cumulant(self, name, order, *, per="site"):
        """Read the connected equal-time cumulant of one translated onsite sum.

        Includes the order factorial. Use per="cell" for the extensive
        contribution per translation cell.
        """
        info = self._data.get("thermal_cumulants", {})
        k = _order(order, "cumulant order")
        if name not in info.get("names", ()) or k not in info.get("orders", ()):
            raise ValueError("cumulant name or order was not requested")
        return self._thermal_series(f"cumulant_{info['names'].index(name)}_{k}", per)

    def field_derivative(self, name, order, *, per="site"):
        """Return d^order log Z(H-sQ)/ds^order at s=0, including the factorial.

        The first two derivatives equal beta times the expectation and
        susceptibility. Higher orders require high_temperature(field_order=...).
        """
        if self._data["input"]["expansion"]["kind"] != "high_temperature":
            raise ValueError("field_derivative requires high_temperature")
        self._thermal_index(name)
        k = _order(order, "order")
        if k < 1 or k > self._data.get("field_order", 2):
            raise ValueError("derivative order must be between 1 and the requested field_order")
        key = f"field_derivative_{k}"
        if "field_order" in self._data:
            return self._thermal_series(key, per)
        value = (self.expectation if k == 1 else self.susceptibility)(name, per=per)
        label = f"{key}_per_{per}"
        if isinstance(value, ExactSeries):
            entry = self._data["series"][value.name]
            return ExactSeries(label, dict(entry, known_order=value.order + 1,
                                           coefficients=["0", *entry["coefficients"]]))
        result = value.shifted(1)
        result.name, result.normalization = label, value.normalization
        return result

    def susceptibility_tensor(self, names=None, *, momentum=None, per="site"):
        """Hermitian susceptibility matrix, optionally restricted to ordered names."""
        names = self.observable_names if names is None else tuple(names)
        if not names:
            raise ValueError("expected named thermal observables")
        return tuple(tuple(self.susceptibility(a, b, momentum=momentum, per=per)
                           for b in names) for a in names)

    def static_response(self, *, per="site"):
        """Read the saved zero-temperature response per physical spin or per='cell'.

        Use energy_derivative and energy_second_derivative for any source,
        susceptibility for a field and stiffness for a twist. Each returns
        a Series through the saved order. For thermal sources use susceptibility().
        """
        return _measure.StaticResponse(self, per)

    def frequency_moments(self, first, second=None, *, momentum=(0,), per="site"):
        """Connected infinite-temperature Fourier moments M[0] through M[order].

        Use a probe name, (name, site), component index or linear combination.
        The first argument is conjugated. The default uses the same probe
        on both sides. Choose per="cell" for matrix sites without spin counts.
        The complex tuple has .real and .imag projections in power order.
        """
        values = _measure.frequency_moments(self, first, first if second is None else second,
                                            momentum, per)
        return _measure.FrequencyMoments(values)

    def frequency_correlation(self, first, second=None, delta=(0,), *, connected=False):
        """Real-space <A(0)^dagger ad_H^k B(delta)> at infinite temperature.

        Returns a complex tuple with .real and .imag projections. Named probes sum their
        components in each cell. Select individual sites with (name, site).
        Only M[0] changes when the product of the means is subtracted.
        """
        values = _measure.frequency_correlation(self, first, first if second is None else second,
                                               delta, connected)
        return _measure.FrequencyMoments(values)

    def _ensure_equal_time(self, momentum):
        if "static_structure" not in self._data:
            if not getattr(self, "_live_thermal", False):
                raise ValueError("no saved equal-time data, request add_covariances() or "
                                 "add_static_structure_factor() before running")
            if not self.observable_names:
                raise ValueError("request named observables or static probes first")
            cfg = deepcopy(self._data["input"])
            probes = cfg.get("observables") or [cfg["observable"]]
            cfg["static_structure"] = dict(probes=probes, momenta=[momentum])
            cfg["expansion"]["order"] = self.order
            extra = (_quad.call("covariance", cfg) if _quad.requested(cfg) else
                     json.loads(_native.thermal_covariance_json(_dumps(cfg))))
            self._data["input"] = cfg
            self._data["series"].update(extra["series"])
            for key in ("static_structure", "static_calculation"):
                self._data[key] = extra[key]

    def covariance(self, first, second, *, momentum=(0,), per="site"):
        """Ordered connected <A(q)^dagger B(q)> for named probes or linear combinations.

        For live thermal results without explicit static probes the first call
        runs and saves a separate equal-time pass for all named observables.
        Loaded results only use saved data. Momentum is in reciprocal units.
        """
        return _measure.covariance(self, first, second, momentum, per)

    def quantum_variance(self, name, *, momentum=(0,), per="site"):
        """Symmetrized equal-time variance minus isothermal susceptibility / beta.

        Requires the same named thermal probe in the equal-time table and
        the response. A nonzero momentum needs spatial susceptibility.
        """
        data = self["input"]
        if (self.get("backend") != "high_temperature" or "classical_schema" in data["model"]
                or not isinstance(name, str)):
            raise ValueError("quantum variance requires a named quantum thermal source")
        equal = data.get("static_structure", {}).get("probes", ())
        sources = data.get("observables", ())
        probe = next((op for op in equal if op.get("name") == name), None)
        if probe is None or probe not in sources:
            raise ValueError("quantum variance requires matching static and response probes")
        q = tuple(momentum)
        chi = self.susceptibility(name, momentum=q, per=per).coefficients
        plus = self.variance(name, momentum=q, per=per)
        minus = self.variance(name, momentum=tuple(-x for x in q), per=per)
        if len(chi) < 2:
            raise ValueError("quantum variance requires susceptibility through beta")
        values = [(a + b)/2 - c for a, b, c in zip(plus.coefficients, minus.coefficients, chi[1:])]
        if isinstance(plus, ExactSeries) and isinstance(minus, ExactSeries):
            return ExactSeries("quantum_variance", dict(known_order=len(values)-1, variable="beta",
                               normalization=f"per {per}", coefficients=list(map(_fraction_text, values))))
        return Series(values, variable="beta", normalization=f"per {per}", name="quantum_variance")

    def qfi(self, first, second=None, *, momentum=(0,), per="site"):
        """SLD quantum Fisher information for a unitary generator.

        At arbitrary q sum the cosine and sine quadratures. A second
        generator selects the cross term. For a pure ground state use
        four times the symmetrized connected equal-time table.
        """
        return _measure.fisher(self, first, second, momentum, per)

    def qfi_at(self, first, second=None, *, delta=(0,)):
        """Fisher matrix element with the second generator translated by delta."""
        return _measure.fisher(self, first, second, (0,), "cell", delta=delta)

    def static_structure_factor(self, first, second=None, *, momentum=(0,), per="site"):
        """Connected equal-time structure factor at any reciprocal wavevector.

        With one operator return variance. With two return their ordered
        covariance. For a saved calculation request add_static_structure_factor
        or add_covariances before running. See covariance for live-result costs.
        """
        if second is None:
            return self.variance(first, momentum=momentum, per=per)
        return self.covariance(first, second, momentum=momentum, per=per)

    def variance(self, name, *, momentum=(0,), per="site"):
        """Real equal-time variance of a translated sum. See covariance for cost."""
        return _measure._real(self.covariance(name, name, momentum=momentum, per=per))

    def covariance_tensor(self, names=None, *, momentum=(0,), per="site"):
        """Ordered matrix of ComplexSeries for selected probes, in the supplied order."""
        if names is None:
            names = (self["static_structure"]["channels"] if "static_structure" in self
                     else self.observable_names)
        names = tuple(names)
        if not names:
            raise ValueError("expected at least one probe")
        return tuple(tuple(self.covariance(a, b, momentum=momentum, per=per) for b in names)
                     for a in names)

    def correlation_length_squared(self, name, *, momentum=(0,), direction=None):
        """Second moment -S''/(2S) in physical length squared at a chosen peak.

        The direction is Cartesian. Omit it for the average over periodic axes.
        """
        return _measure.length_squared(self, name, momentum, direction)

    def correlation_length(self, name, *, at, momentum=(0,), direction=None, order=None):
        """Square root of the truncated second-moment series at beta or lambda."""
        series = self.correlation_length_squared(name, momentum=momentum, direction=direction)
        if order is not None:
            series = series.truncate(order)
        squared = series(float(at))
        if not math.isfinite(squared) or squared < 0:
            raise ValueError("invalid squared length, check the peak momentum and truncation")
        return math.sqrt(squared)

    def to_dict(self):
        """Copy the native result and input. Use save() to preserve a grouped site map too."""
        return deepcopy(self._data)

    def to_decimal_dict(self):
        """Return saved quad number tokens as Decimal, including hopping and probes."""
        if not _quad.requested(self._data):
            raise ValueError("to_decimal_dict requires a quad result")
        return json.loads(_quad.dumps(self._data), parse_float=Decimal)

    def save(self, path):
        """Save the full result, including input, precision and runtime metadata."""
        companion = Path(str(path) + ".sites.json")
        if not hasattr(self, "_site_map") and companion.exists():
            raise ValueError("existing site map would conflict with an ungrouped result")
        Path(path).write_text(_quad.save(self._data) + "\n")
        if hasattr(self, "_site_map"):
            companion.write_text(
                json.dumps(self._site_map, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        """Read a saved calculation without launching a solver.

        Result.load detects floating and exact series, NLCE plans and
        results, thermal Rényi mutual information and strong coupling.
        For experimental coupled spectra, ground-state moments and
        ground-state Rényi entropy, call load on glc.experimental.CoupledResult,
        GroundMomentsResult or RenyiResult respectively.

        For grouped spins keep <path>.sites.json alongside the result to
        enable original site lookups by index. On ordinary series results,
        use describe() to see available measurements.
        """
        data = _quad.load_result(Path(path).read_text())
        result = _result(data) if cls is Result else cls(data)
        sidecar = Path(str(path) + ".sites.json")
        if sidecar.is_file():
            from .calculations import _digest
            mapping = json.loads(sidecar.read_text())
            if mapping.get("version") != 1 or mapping.get("model_sha256") != _digest(
                    data.get("input", {}).get("model")):
                raise ValueError("physical site map does not match this result")
            result._site_map = mapping
        return result

    def site_map(self):
        """Original physical sites for a grouped calculation."""
        if not hasattr(self, "_site_map"):
            raise ValueError("no physical site map associated with this result")
        return deepcopy(self._site_map)

    @property
    def hopping(self):
        """Real-space hopping keyed by (row flavor, column flavor, cell translation).

        Each value is a tuple of complex coefficients from power zero through
        the computed order. Translation is column cell minus row cell. An
        empty mapping is returned when hopping was not requested.
        """
        if "hopping" not in self._data:
            return {}
        if "coefficient_encoding" in self._data or self._data.get("arithmetic") == "rational":
            raise ValueError("use ExactResult for encoded coefficients")
        table = {}
        try:
            count = len(self._data.get("excitation_flavors", ())) or self._data.get("sites_per_cell", 0)
            for entry in self._data["hopping"]:
                a, b, delta = entry["a"], entry["b"], tuple(entry["delta"])
                if (len(delta) != 3 or any(type(i) is not int for i in (a, b, *delta))
                        or not 0 <= a < count or not 0 <= b < count):
                    raise ValueError("invalid hopping index")
                key = a, b, delta
                if key in table:
                    raise ValueError("duplicate hopping entry")
                values = entry["coefficients"]
                if len(values) != self.order + 1 or entry.get("known_order", self.order) != self.order:
                    raise ValueError("inconsistent hopping order")
                table[key] = tuple(_complex_coefficient(z) for z in values)
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("malformed hopping table") from exc
        return table

    def physical_correlation(self, channel, a, b, delta=(0,), *, connected=False):
        """Static spin or moment correlation in original physical cell coordinates.

        Use site handles on a live result or original zero-based site indices
        after loading. The result includes the weights of both projections.
        """
        return self.correlation((channel, a), (channel, b), delta, connected=connected)

    def correlation(self, a, b, delta=(0,), *, connected=False):
        """Complex coefficients of <A(0)^dagger B(delta)> in translation cells.

        Each selector is a saved channel name, (name, site), a raw component
        index or a mapping from these selectors to complex coefficients.
        """
        return _measure.correlation(self, a, b, delta, connected)

    def connected_correlation(self, a, b, delta=(0,)):
        """Ordered real-space correlation with the product of means subtracted."""
        return self.correlation(a, b, delta, connected=True)

    def connected_correlations(self, a, b):
        """Sparse map from cell translation triples to ordered connected coefficients."""
        return _measure.connected_correlations(self, a, b)

    def neutron_intensity(self, momentum, *, components=None, form_factor=1., direction=None,
                          per="site", sector="static"):
        """Unpolarized connected magnetic weight series for static, one or two sectors."""
        return _neutron.intensity(self, momentum, components, form_factor, direction, per, sector)

    def neutron_spectrum(self, momenta, *, components=None, form_factor=1., direction=None,
                         per="site", sector="one", **options):
        """Transverse magnetic weights by degenerate energy group, with optional pair broadening."""
        return _neutron.spectrum(self, momenta, components, form_factor, direction, per, sector, options)

    def one_particle_weight(self, probe, *, momentum):
        """Read the integrated Series for a named probe at one saved reciprocal momentum.

        Uses the stored series key without diagonalization. For a new momentum
        use spectrum([q])[0].total_weight_series(probe).
        """
        return particles.saved_weight(self, probe, momentum)

    def spectrum(self, momenta, *, at=1.0, order=None, probes=None):
        """Evaluate saved hopping and response amplitudes at new momenta.

        Optional probes maps output labels to combinations of saved amplitudes.
        Momenta are lists in reciprocal lattice coordinates. This evaluates
        truncated series, not extrapolated gaps. Multiband energies are found
        by diagonalizing the truncated Bloch matrix. For each point, iterate
        point.levels and read level.energy, level.bands and level.weight(name).
        Weights sum degenerate bands once. Use point.total_weight(name) at
        this coupling or point.total_weight_series(name) for the Taylor series.
        The original tensors remain accessible by dictionary key.
        """
        top = -1 if order is None else _order(order)
        data = _measure.response_data(self, probes, include_pairs=False)
        if _quad.requested(data):
            points = _quad.call("spectrum", data, momenta=momenta, at=at, order=top)
        else:
            points = json.loads(_native.spectrum_json(_dumps(data), _dumps(momenta), at, top))
        return [particles.Spectrum(point) for point in points]

    def isolated_pair_series(self):
        """Directly selected poles at the saved momenta, in request order.

        Return a list of glc.pairs.IsolatedPairSeries points from an
        add_isolated_pair calculation. Each point has poles and bound_states.
        Each pole has an energy Series. With dynamical probes, pole.weight(name)
        gives the multiplet's Series and point.total_weight(name) gives the
        entire selected family's Series. No new momentum solve is performed.
        """
        if "isolated_pair" not in self:
            raise ValueError("isolated_pair_series requires an add_isolated_pair calculation")
        family = self["isolated_pair"]
        return [pairs.IsolatedPairSeries(point, self) for point in family["momenta"]]

    def pair_weight_series(self, momenta, *, probes=None):
        """Return the integrated pair tensors at the highest guaranteed common order.

        Return one glc.pairs.PairWeightSeries dictionary per momentum, in
        input order. Use point.probes for the names and point.total_weight(name)
        for the per-spin Series over the full retained pair sector. The
        complex tensor coefficients remain in point["total_tensor_series"].

        If the saved real-space amplitudes are known through N and vanish
        below d, their tensor is fixed through N+d. This uses exact zeros
        before Fourier transformation. Read the resulting Series.order.
        """
        data = _measure.response_data(self, probes)
        if _quad.requested(data):
            points = _quad.call("pair-weights", data, momenta=momenta)
        else:
            points = json.loads(_native.pair_weight_series_json(_dumps(data), _dumps(momenta)))
        return [pairs.PairWeightSeries(point) for point in points]

    def pair_bound_series(self, momenta, *, cutoff=None, fixed_cutoff=False, order=None, mesh=32, max_dimension=2048,
                          tolerance=1e-7, relative_parity=None, relative_axis=0,
                          flavor_exchange=None, probes=None):
        """Expand isolated pair poles about zero coupling from saved coefficients.

        Return one glc.pairs.PairBoundSeries dictionary per momentum, in
        input order. Use point.bound_states for bound poles or point.poles
        for all accepted poles. The labels refer to small positive lambda.
        An empty tuple leaves finite-coupling binding open.

        pole.energy and, with dynamical probes, pole.weight(name) are Series
        starting at power zero. The weight sums the whole multiplet per spin.
        Read each Series.order separately. The vector and amplitude orders
        are available as pole.vector_order and pole.amplitude_order.
        Each entry of point["shells"] retains its continuum intervals at
        the splitting order, raw pole tensors and rejected candidates.

        The solver chooses a radius per momentum and grows it if the pole
        checks require more space. Pass cutoff as a starting minimum, or
        set fixed_cutoff=True with a radius to reproduce a fixed box.
        cutoff_history records the radii tried. cutoff_limited means a
        further increase would have exceeded max_dimension.
        """
        if self.two_particle is None:
            raise ValueError("pair_bound_series requires a two_particle calculation")
        if not isinstance(fixed_cutoff, bool) or (fixed_cutoff and cutoff is None):
            raise ValueError("fixed_cutoff must be Boolean and requires a cutoff when enabled")
        radius = -1 if cutoff is None else _order(cutoff, "cutoff")
        top = -1 if order is None else _order(order)
        parity = {None: -1, "even": 0, "odd": 1}
        exchange = {None: 0, "symmetric": 1, "antisymmetric": -1}
        if relative_parity not in parity or flavor_exchange not in exchange:
            raise ValueError("invalid relative_parity or flavor_exchange")
        if _quad.requested(self._data):
            points = _quad.call("pair-bound-series", _measure.response_data(self, probes),
                              momenta=momenta, order=top, cutoff=radius, mesh=_order(mesh, "mesh"),
                              max_dimension=_order(max_dimension, "max_dimension"), tolerance=tolerance,
                              relative_parity=parity[relative_parity], relative_axis=_order(relative_axis),
                              flavor_exchange=exchange[flavor_exchange], fixed_cutoff=fixed_cutoff)
        else:
            points = json.loads(_native.pair_bound_series_json(
                _dumps(_measure.response_data(self, probes)), _dumps(momenta), top,
                radius, _order(mesh, "mesh"),
                _order(max_dimension, "max_dimension"), float(tolerance), parity[relative_parity],
                _order(relative_axis, "relative_axis"), exchange[flavor_exchange], fixed_cutoff))
        return [pairs.PairBoundSeries(point) for point in points]

    def pair_spectrum(self, momenta, *, cutoff, at=1.0, order=None, mesh=32, max_dimension=2048,
                      frequencies=None, eta=None, probes=None):
        """Solve the open relative-coordinate problem for a saved pair series.

        Momenta are fractional reciprocal vectors. The cutoff is a radius in
        unit cells. The continuum is estimated independently of the open box,
        using an even mesh per direction. Only candidates separated from its
        enclosure after leakage and cutoff checks are classified as isolated.
        Results refer to the truncated Hamiltonian at the given coupling.
        Return one glc.pairs.PairSpectrum dictionary per momentum, in input
        order. point.levels groups degenerate energies once. point.bound_states
        selects groups below the continuum and point.poles includes all
        resolved isolated groups. Inspect point.unresolved separately.

        With named probes, level.weight(name), point.total_weight(name) and
        point.continuum_weight(name) give integrated weights per spin without
        a frequency grid. The continuum excludes all poles and unresolved
        groups. Pass frequencies and a positive Lorentzian half width eta
        together for point.spectrum(name). Set scattering_only=True on that
        method to broaden only the continuum groups.
        """
        if self.two_particle is None:
            raise ValueError("pair_spectrum requires a two_particle calculation")
        top = -1 if order is None else _order(order)
        grid = [] if frequencies is None else list(frequencies)
        if frequencies is not None or eta is not None:
            if not grid or eta is None or not math.isfinite(eta) or eta <= 0:
                raise ValueError("supply frequencies and a positive finite eta together")
        if _quad.requested(self._data):
            points = _quad.call("pair-spectrum", _measure.response_data(self, probes),
                              momenta=momenta, order=top, at=at, cutoff=_order(cutoff, "cutoff"),
                              mesh=_order(mesh, "mesh"), max_dimension=_order(max_dimension, "max_dimension"),
                              frequencies=grid, eta=0 if eta is None else eta)
        else:
            points = json.loads(_native.pair_spectrum_json(
                _dumps(_measure.response_data(self, probes)), _dumps(momenta), float(at), top,
                _order(cutoff, "cutoff"), _order(mesh, "mesh"),
                _order(max_dimension, "max_dimension"), grid, 0.0 if eta is None else float(eta)))
        return [pairs.PairSpectrum(point) for point in points]

    def branches(self, momentum, *, direction=None, order=None):
        """Return all formal branches at one momentum, with multiplicity and energy Series.

        Supply direction for slope and curvature Series along q + t direction.
        Both are None at unresolved crossings. As in band_branches(), rational
        hopping is rounded for numerical diagonalization.
        """
        point, = self.band_branches([momentum], direction=direction, order=order)
        return tuple(particles.Branch(branch) for branch in point["branches"])

    def band_branches(self, momenta, *, direction=None, order=None):
        """Formal energies grouped by multiplicity and optional q+t*direction derivatives.

        Momentum and direction use fractional reciprocal coordinates. At an
        unresolved crossing the energies remain available without derivatives.
        """
        top = -1 if order is None else _order(order)
        if _quad.requested(self._data):
            return _quad.call("band-series", self._data, momenta=momenta, direction=direction, order=top)
        return json.loads(_native.band_branches_json(
            _dumps(self._data), _dumps(momenta), _dumps(direction), top))

    def band_series(self, momentum):
        """Return the dispersion series for a single excitation flavor.

        For multiple flavors use branches(momentum) for formal series
        or spectrum([momentum], at=x) for energies at coupling x. In
        general the coefficient matrices do not share an eigenbasis.
        """
        point = self.spectrum([momentum], at=0)[0]
        if "series" not in point:
            raise ValueError("band_series requires exactly one excitation flavor")
        entry = point["series"]
        return Series(entry["coefficients"], variable="lambda", normalization="excitation energy")


def _canonical(text):
    if not isinstance(text, str):
        raise ValueError("expected a reduced fraction string")
    # Some valid coefficients exceed Python's decimal-string digit cap.
    # Parse exact digits without changing process-wide security settings.
    match = re.fullmatch(r"(0|-?[1-9][0-9]*)(?:/([1-9][0-9]*))?", text)
    if not match:
        raise ValueError("noncanonical rational coefficient")
    n, d = match.groups()
    numerator = int(Decimal(n))
    denominator = int(Decimal(d)) if d else 1
    if d and (denominator == 1 or math.gcd(numerator, denominator) != 1):
        raise ValueError("noncanonical rational coefficient")
    return Fraction(numerator, denominator)



def _fraction_text(v):
    # Decimal avoids the Python decimal string length cap for very large integers.
    return str(Decimal(v.numerator)) + (f"/{Decimal(v.denominator)}" if v.denominator != 1 else "")


class ExactSeries:
    """Rational Taylor coefficients with an optional exact additive log constant."""
    def __init__(self, name, entry):
        self.name = name
        self.order = _order(entry["known_order"])
        self.variable = entry["variable"]
        self.normalization = entry["normalization"]
        self.coefficients = tuple(_canonical(x) for x in entry["coefficients"])
        if len(self.coefficients) != self.order + 1:
            raise ValueError("saved series order and coefficient count disagree")
        self.log_offset = None
        if "log_offset" in entry:
            offset = entry["log_offset"]
            arg = _canonical(offset["argument"])
            if arg.denominator != 1 or arg <= 0:
                raise ValueError("expected a positive integer logarithm argument")
            self.log_offset = (int(arg), _canonical(offset["multiplier"]))

    @property
    def coefficients_text(self):
        """JSON-ready reduced fraction strings through the known order, excluding log_offset."""
        return tuple(map(_fraction_text, self.coefficients))

    def to_numeric(self):
        """Explicitly round to Python floats, including the logarithmic constant."""
        values = list(map(float, self.coefficients))
        if self.log_offset is not None:
            arg, factor = self.log_offset
            values[0] += float(factor) * math.log(arg)
        return Series(values, variable=self.variable, normalization=self.normalization, name=self.name)


class ExactResult(_measure._exact_spatial, Result):
    """Rational results support exact source weights and loading without GMP."""
    def __init__(self, data):
        super().__init__(data)
        if (data.get("arithmetic") != "rational" or data.get("schema_version") != 2
                or data.get("coefficient_encoding") != "reduced_fraction"):
            raise ValueError("unknown exact coefficient encoding")
        for name in self.series_names:
            s = self.series(name)
            thermal = data["backend"] == "high_temperature"
            reduced = thermal and name.startswith(("energy_", "observable_", "susceptibility_"))
            if s.order != self.order - int(reduced) or s.variable != ("beta" if thermal else "lambda"):
                raise ValueError("inconsistent exact series order or variable")
            if (s.log_offset is not None) != name.startswith(("log_partition_", "entropy_over_kB_")):
                raise ValueError("inconsistent logarithmic offset")

        self._read_exact_rows()
        self._hopping = {}
        if "hopping" in data:
            count = data["sites_per_cell"]
            if data["backend"] != "ising" or data["excitation_flavors"] != [
                {"index": i, "site_index": i, "local_level": 1} for i in range(count)
            ]:
                raise ValueError("invalid exact excitation flavors")
            for entry in data["hopping"]:
                a, b, delta = entry["a"], entry["b"], tuple(entry["delta"])
                if (len(delta) != 3 or any(type(i) is not int for i in (a, b, *delta))
                        or not 0 <= a < count or not 0 <= b < count):
                    raise ValueError("invalid exact hopping index")
                key = a, b, delta
                if key in self._hopping:
                    raise ValueError("duplicate exact hopping")
                coeff = tuple(_canonical(x) for x in entry["coefficients"])
                if entry["known_order"] != self.order or len(coeff) != self.order + 1:
                    raise ValueError("inconsistent exact hopping order")
                self._hopping[key] = coeff
            if not all((i, i, (0, 0, 0)) in self._hopping for i in range(count)):
                raise ValueError("missing onsite excitation series")
            for (a, b, delta), values in self._hopping.items():
                if self._hopping.get((b, a, tuple(-i for i in delta))) != values:
                    raise ValueError("nonreciprocal exact hopping")

    def series(self, name):
        """Return a named ExactSeries, retaining fractions and any log_offset."""
        return ExactSeries(name, self._data["series"][name])

    @staticmethod
    def _source_terms(op):
        # Avoid the floating source path, including for a bare name on one
        # side of a mixed susceptibility.
        if isinstance(op, str):
            yield op, Fraction(1)
            return
        if not isinstance(op, Mapping) or not op:
            raise ValueError("expected a source name or a nonempty source mapping")
        for key, weight in op.items():
            if not isinstance(key, str):
                raise ValueError("source combinations require named channels")
            error = "exact source weights must be integers, fractions, finite decimals or rational strings"
            if isinstance(weight, bool) or not isinstance(weight, (Integral, Fraction, Decimal, str)):
                raise ValueError(error)
            try:
                value = Fraction(int(weight) if isinstance(weight, Integral) else weight)
            except (ValueError, ZeroDivisionError, OverflowError) as exc:
                raise ValueError(error) from exc
            yield key, value

    @staticmethod
    def _source_sum(name, per, weighted):
        # Source series have no additive logarithm. Preserve the original
        # normalization and every known power, even if the weights vanish.
        terms = tuple(weighted)
        out = copy(terms[0][1])
        out.name = name
        out.coefficients = tuple(sum(w * s.coefficients[i] for w, s in terms)
                                 for i in range(out.order + 1))
        return out

    @property
    def coefficients_hex(self):
        """Rational coefficients require an explicit conversion to floating point."""
        raise TypeError("exact results store fractions, use result.series(name).coefficients "
                        "or result.series(name).to_numeric().coefficients_hex")

    @property
    def hopping(self):
        """Real-space coefficients keyed by (row site, column site, cell translation)."""
        return dict(self._hopping)

    def band_branches(self, momenta, *, direction=None, order=None):
        """Resolve numerical Taylor branches after rounding the rational hopping.

        The exact scalar method is band_series. Momentum and direction are
        in reciprocal lattice units and may contain Fraction instances.
        """
        points = [[float(x) for x in q] for q in momenta]
        u = None if direction is None else [float(x) for x in direction]
        top = -1 if order is None else _order(order)
        return json.loads(_native.band_branches_json(
            _dumps(self._numeric_hopping()), _dumps(points), _dumps(u), top))

    def band_series(self, momentum):
        """Exact scalar dispersion for rational cosine phases in reciprocal cell units."""
        if not self._hopping:
            raise ValueError("no excitation series was calculated")
        q = tuple(Fraction(x) for x in momentum)
        if not 1 <= len(q) <= 3:
            raise ValueError("momentum must have 1 to 3 entries")
        cosine = {1: 1, 2: -1, 3: Fraction(-1, 2), 4: 0, 6: Fraction(1, 2)}
        diag = [[Fraction(0)] * (self.order + 1) for _ in range(self["sites_per_cell"])]
        for (a, b, delta), values in self._hopping.items():
            if a != b:
                raise ValueError("coupled bands require numerical spectrum()")
            phase = sum(x * y for x, y in zip(q, delta))
            if phase.denominator not in cosine:
                raise ValueError("unsupported rational cosine phase, use spectrum()")
            for j, v in enumerate(values):
                diag[a][j] += v * cosine[phase.denominator]
        if any(v != diag[0] for v in diag):
            raise ValueError("distinct bands require numerical spectrum()")
        return ExactSeries("dispersion", {
            "variable": "lambda", "known_order": self.order, "normalization": "excitation energy",
            "coefficients": list(map(_fraction_text, diag[0])),
        })

    def _numeric_hopping(self):
        if not self._hopping:
            raise ValueError("no excitation series was calculated")
        # Diagonalization needs only the basis positions, never the original couplings.
        model = self["input"]["model"]
        geometry = {
            "dimension": model.get("dimension", 1),
            "sites": [{"position": s.get("position", [0, 0, 0])} for s in model["sites"]],
        }
        return {
            "input": {"model": geometry},
            "computed_order": self.order,
            "excitation_flavors": self["excitation_flavors"],
            "hopping": [
                {"a": a, "b": b, "delta": delta, "coefficients": [[float(v), 0] for v in c]}
                for (a, b, delta), c in self._hopping.items()
            ],
        }

    def spectrum(self, momenta, *, at=1.0, order=None):
        """Numerically evaluate the saved rational hoppings and diagonalize each Bloch matrix."""
        payload = self._numeric_hopping()
        points = [[float(x) for x in q] for q in momenta]
        top = -1 if order is None else _order(order)
        records = json.loads(_native.spectrum_json(_dumps(payload), _dumps(points), float(at), top))
        return [particles.Spectrum(point) for point in records]


def _result(data):
    if data.get("backend") == "strong_coupling":
        return experimental.StrongCouplingResult(data)
    if data.get("experimental") == "thermal_renyi_v1":
        from .experimental import ThermalRenyiResult
        return ThermalRenyiResult(data)
    if data.get("backend") in ("nlce_quench", "nlce_diagonal_ensemble"):
        return (QuenchResult if data["backend"] == "nlce_quench" else DiagonalEnsembleResult)(data)
    if data.get("backend") == "nlce_entanglement":
        return NLCEEntanglement(data)
    if data.get("backend") == "nlce_log_negativity":
        return NLCELogNegativity(data)
    if data.get("backend") in ("nlce", "nlce_plan"):
        return (NLCEResult if data["backend"] == "nlce" else NLCEPlan)(data)
    if "coefficient_encoding" in data or data.get("arithmetic") == "rational":
        return ExactResult(data)
    return Result(data)


def _entropy_method(name):
    methods = {"original": _native.EntropyRegularization.OriginalPower,
               "fractional": _native.EntropyRegularization.FractionalPower}
    if name not in methods:
        raise ValueError("regularization must be 'original' or 'fractional'")
    return methods[name]


def entropy_energy_series(log_partition):
    """Entropy in e-e_infinity, from per-site logZ; preserves its known order."""
    value = _native.entropy_energy_series(_series(log_partition))
    return Series._from_native(value, variable="energy_shift", normalization="entropy per site")


def entropy_regularizer(log_partition, ground_energy, alpha, *, regularization="original"):
    """Normalized entropy auxiliary series in y=(e-e_infinity)/(e_infinity-e0)."""
    value = _native.entropy_regularizer(_series(log_partition), ground_energy, alpha,
                                       _entropy_method(regularization))
    return Series._from_native(value, variable="y", normalization="R(0)=1")


def entropy_pade(log_partition, ground_energy, alpha, numerator_order, denominator_order,
                 *, regularization="original"):
    """Continue gapless thermodynamics with explicit independent e0 and alpha.

    Assumes zero residual entropy and C ~ A*T**alpha. Units are per site,
    kB=1 and the energy unit used by beta coefficients. The fit does not
    determine these assumptions or susceptibility. Inspect poles, conditioning
    and full-interval concavity before treating its energy-parametric curve as
    a physical continuation; point evaluation only checks local derivatives.
    """
    return _native.entropy_pade(_series(log_partition), ground_energy, alpha,
                                _order(numerator_order), _order(denominator_order),
                                _entropy_method(regularization))


from . import experimental  # uses the series and pair decoders above
