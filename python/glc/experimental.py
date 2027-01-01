"""Experimental calculations and compatibility imports for earlier GLC releases."""

# Compatibility imports for calculations written before GLC 0.29.
from . import (NLCEPlan, NLCEResult, nlce, sites, bonds, cells, rectangles,
               simplices, tiles, unit, units)

import json
import math
import warnings
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType

from . import (ComplexSeries, Result, Series, TwoParticle, _complex_coefficient, _dumps, _native, _order, _quad,
               measurements, native_input, pairs)
from ._strong import StrongCouplingResult, strong_coupling
from .calculations import _calculation, _digest, _named
from ._nlce import _nlce
from ._nlce_states import (_cut_planes, renyi_entropy as _nlce_entropy, NLCEEntanglement,
                           spin_product, product_state, quench_nlce, diagonal_ensemble_nlce,
                           QuenchResult, DiagonalEnsembleResult)


def pair_green(result, momenta, *, at=1., order=None, mesh=16, max_mesh=None,
               tolerance=1e-8, frequencies=None, eta=None, probes=None,
               find_poles=True, max_workspace_bytes=512 * 1024**2):
    """Compatibility wrapper for solver="green" on pair and coupled results."""
    if isinstance(result, CoupledResult):
        evaluate = result.spectrum
    elif isinstance(result, Result):
        evaluate = result.pair_spectrum
    else:
        raise ValueError("pair_green requires a two_particle or coupled result")
    return evaluate(momenta, solver="green", at=at, order=order, mesh=mesh, max_mesh=max_mesh,
                    tolerance=tolerance, frequencies=frequencies, eta=eta, probes=probes,
                    find_poles=find_poles, max_workspace_bytes=max_workspace_bytes)


def renormalized_high_temperature(m, *, order, field_order=2, arithmetic=None,
                                  symmetry=None, limits=None):
    """Compatibility wrapper for classical vertex-renormalized series.

    Prefer glc.high_temperature(m, order=..., algorithm="renormalized").
    This wrapper retains the original experimental_renormalized request and
    result labels for replay. Spatial insertions remain unsupported.
    """
    from .calculations import high_temperature
    calc = high_temperature(m, order=order, field_order=field_order, arithmetic=arithmetic,
                            symmetry=symmetry, limits=limits)
    if not calc.classical:
        raise ValueError("renormalized diagrams require classical spins at every site")
    calc.exp["algorithm"] = "experimental_renormalized"
    return calc


_MOMENTS = "ground_frequency_moments"


def frequency_moments(calculation, probes, *, powers, threads=None, progress=None):
    """Full zero-temperature spectral moments as independent series in lambda.

    Pass a floating ising, high_field or local_product calculation without
    other measurements. Supply a mapping of named probes and a nonempty
    sequence of distinct integer powers. Negative powers use the inverse of
    H-E on the excited subspace. The calculation order is the
    Taylor order, independent of the frequency powers. See ground-moments.md.
    """
    if not isinstance(calculation, _calculation):
        raise TypeError("pass a high_field, ising or local_product calculation")
    if calculation.exact or calculation.frequency or calculation.thermal:
        raise ValueError("ground frequency moments require floating zero temperature")
    if (calculation.obs or calculation.sectors or
            set(calculation.options) - {"limits", "symmetry"}):
        raise ValueError("use a calculation without other measurements for ground moments")
    if calculation.options.get("symmetry", {}).get("enabled"):
        raise ValueError("experimental ground moments support translations only")
    if not isinstance(probes, Mapping) or not probes:
        raise ValueError("provide a nonempty mapping of named probes")
    if isinstance(powers, (str, bytes, Mapping)):
        raise ValueError("provide a sequence of frequency powers")
    requested = [measurements._ground_power(k) for k in powers]
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("expected distinct integer frequency powers")
    cfg = calculation.request()
    cfg["experimental"] = "ground_moments_v1"
    cfg[_MOMENTS] = dict(powers=requested, probes=[
        dict(calculation.layout.probe(q), name=_named(name)) for name, q in probes.items()])
    if threads is not None:
        if not _order(threads, "threads"):
            raise ValueError("threads must be positive")
        cfg.setdefault("limits", {})["threads"] = int(threads)
    data = (_quad.call("run", native_input(cfg), progress=progress) if _quad.requested(cfg)
            else json.loads(_native.run_json(_dumps(native_input(cfg)), -1, progress)))
    if calculation.layout.grouped:
        data["physical_site_map"] = calculation.site_map()
    result = GroundMomentsResult(data)
    result._physical_handles = tuple(calculation.layout.m._spaces)
    return result


class GroundMomentsResult(measurements._moment_series, Mapping):
    """Ordered full-spectrum moment series, with a connected zeroth power."""

    _moment_power = staticmethod(measurements._ground_power)
    _moment_section = _MOMENTS
    _moment_variable = "lambda"

    def __init__(self, data):
        if data.get("experimental") != "ground_moments_v1":
            raise ValueError("expected an experimental ground frequency moment result")
        self._data = dict(data)
        self.order = _order(data["computed_order"])
        self.powers = tuple(data["input"][_MOMENTS]["powers"])
        section = data[_MOMENTS]
        self.probes = tuple(section["channels"])
        if (not self.powers or len(set(self.powers)) != len(self.powers) or
                set(section["moments"]) != {str(measurements._ground_power(k)) for k in self.powers} or
                self.probes != tuple(p["name"] for p in data["input"][_MOMENTS]["probes"])):
            raise ValueError("inconsistent ground moment result")
        size = len(section["components"])
        if len(section["means"]) != (size if 0 in self.powers else 0):
            raise ValueError("inconsistent ground moment means")

        def check(row):
            for key in ("coefficients", "residuals"):
                if key == "residuals" and key not in row:
                    continue
                if len(row[key]) != self.order + 1:
                    raise ValueError("invalid ground moment series length")
                for z in row[key]:
                    measurements._number(_complex_coefficient(z))

        for mean in section["means"]:
            check(mean)
        for rows in section["moments"].values():
            seen = set()
            for row in rows:
                a, b = (_order(row[k]) for k in ("a", "b"))
                key = a, b, measurements._check_delta(self, row["delta"], True)
                if a >= size or b >= size or key in seen:
                    raise ValueError("invalid or repeated ground moment component pair")
                seen.add(key)
                check(row)
        if "physical_site_map" in data:
            self._site_map = data["physical_site_map"]
            if self._site_map["model_sha256"] != _digest(data["input"]["model"]):
                raise ValueError("inconsistent ground moment site map")

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def save(self, path):
        """Save all requested powers, translations, means and input."""
        Path(path).write_text(_quad.save(self._data, indent=None) + "\n")

    @classmethod
    def load(cls, path):
        """Reload without a new solve."""
        return cls(_quad.load_result(Path(path).read_text()))


def renyi_entropy(calculation, *, planes, indices=(2,), threads=None, progress=None,
                  plan_only=False):
    """Ground-state Rényi entropy per primitive cell along a spatial cut.

    Each (normal, offset) uses a primitive integer reciprocal normal and
    fractional lattice coordinates. The positive side has normal.r >= offset.
    One plane gives the interface entropy. Two or three give the mean edge
    or corner contribution after subtracting lower-codimension terms.
    Ground-state NLCE accepts positive real indices including 1 (von
    Neumann). Use plan_only=True to inspect its workspace. Perturbative
    indices must be integers >= 2. The logarithm is natural. Spin blocks
    must stay on one side of every translated cut.
    """
    if isinstance(calculation, _nlce):
        return _nlce_entropy(calculation, planes=planes, indices=indices, threads=threads,
                             progress=progress, plan_only=plan_only)
    if not isinstance(calculation, _calculation):
        raise TypeError("pass a high_field, ising, local_product or ground-state nlce calculation")
    if plan_only or calculation.exact or calculation.frequency or calculation.thermal:
        raise ValueError("Rényi entropy requires floating zero temperature and plan_only needs NLCE")
    if (calculation.obs or calculation.sectors or
            set(calculation.options) - {"limits", "symmetry"}):
        raise ValueError("use a calculation without other measurements")
    if calculation.options.get("symmetry", {}).get("enabled"):
        raise ValueError("experimental Rényi entropy supports translations only")
    cfg = calculation.request()
    cuts = _cut_planes(planes, cfg["model"]["dimension"])
    wanted = [_order(i, "Rényi index") for i in indices]
    if not wanted or min(wanted) < 2 or len(set(wanted)) != len(wanted):
        raise ValueError("provide distinct integer Rényi indices >= 2")
    cfg["experimental"] = "renyi_v1"
    cfg["renyi_entropy"] = dict(planes=cuts, indices=wanted)
    if threads is not None:
        if not _order(threads, "threads"):
            raise ValueError("threads must be positive")
        cfg.setdefault("limits", {})["threads"] = int(threads)
    data = (_quad.call("run", native_input(cfg), progress=progress) if _quad.requested(cfg)
            else json.loads(_native.run_json(_dumps(native_input(cfg)), -1, progress)))
    if calculation.layout.grouped:
        data["physical_site_map"] = calculation.site_map()
    return RenyiResult(data)


class _CutResult(Mapping):
    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def save(self, path):
        """Save the input, cut geometry, coefficients and counters."""
        Path(path).write_text(_quad.save(self._data, indent=None) + "\n")

    @classmethod
    def load(cls, path):
        """Reload without a new solve."""
        return cls(_quad.load_result(Path(path).read_text()))


class RenyiResult(_CutResult):
    """Series indexed by Rényi index, with the cut, normalization and solver counters."""

    def __init__(self, data):
        if data.get("experimental") != "renyi_v1":
            raise ValueError("expected an experimental Rényi entropy result")
        self._data = dict(data)
        self.order = _order(data["computed_order"])
        request = data["input"]["renyi_entropy"]
        self.indices = tuple(_order(i) for i in request["indices"])
        section = data["renyi_entropy"]
        rows = section["coefficients"]
        if (not self.indices or min(self.indices) < 2 or len(set(self.indices)) != len(self.indices)
                or set(rows) != {str(i) for i in self.indices}
                or section["codimension"] != len(request["planes"])
                or not 1 <= section["codimension"] <= data["input"]["model"]["dimension"]):
            raise ValueError("inconsistent Rényi request and result")
        for row in rows.values():
            if len(row) != self.order + 1 or not all(map(math.isfinite, row)):
                raise ValueError("invalid Rényi coefficient or series length")
        if ("physical_site_map" in data and
                data["physical_site_map"]["model_sha256"] != _digest(data["input"]["model"])):
            raise ValueError("inconsistent Rényi site map")

    def series(self, index=2):
        """Return the ordinary Taylor series in lambda for one requested index."""
        if _order(index, "Rényi index") not in self.indices:
            raise ValueError(f"Rényi index {index} was not requested")
        s = self["renyi_entropy"]
        return Series(s["coefficients"][str(index)], variable="lambda",
                      name=f"renyi_{index}", normalization=s["normalization"])



def renyi_mutual_information(calculation, *, planes, indices=(2,), method="auto",
                             threads=None, progress=None, plan_only=False):
    """Compute high-temperature Rényi mutual information in powers of beta.

    Pass an unmeasured high_temperature calculation on ordinary quantum
    spins. Supply one to three (integer normal, fractional offset) planes
    and distinct integer indices >= 2. A single plane measures an interface.
    Intersecting planes isolate the mean signed edge or corner contribution.
    The series uses natural logs per primitive cell along the intersection.

    The automatic method uses rectangles on eligible nearest-neighbour
    chains and Cartesian lattices, and interaction clusters elsewhere.
    Use plan_only=True to inspect cluster and memory estimates.
    """
    from . import run
    if not isinstance(calculation, _calculation) or not calculation.thermal:
        raise TypeError("pass a high_temperature calculation")
    if calculation.classical or calculation.layout.local:
        raise ValueError("thermal Rényi mutual information requires ordinary quantum spins")
    if (calculation.obs or calculation.sectors or
            set(calculation.options) - {"limits", "symmetry"}):
        raise ValueError("use a calculation without other measurements")
    if not isinstance(plan_only, bool):
        raise TypeError("plan_only must be bool")
    if method not in ("auto", "clusters", "rectangles"):
        raise ValueError("method must be auto, clusters or rectangles")
    cfg = calculation.request()
    cuts = _cut_planes(planes, cfg["model"]["dimension"])
    wanted = [_order(i, "Rényi index") for i in indices]
    if not wanted or min(wanted) < 2 or len(set(wanted)) != len(wanted):
        raise ValueError("provide distinct integer Rényi indices >= 2")
    cfg["experimental"] = "thermal_renyi_v1"
    cfg["renyi_mutual_information"] = dict(planes=cuts, indices=wanted,
                                           method=method, plan_only=plan_only)
    return run(cfg, threads=threads, progress=progress)


class ThermalRenyiResult(_CutResult):
    """Thermal mutual-information series, cut geometry and resource estimates."""

    def __init__(self, data):
        if data.get("experimental") != "thermal_renyi_v1":
            raise ValueError("expected a thermal Rényi mutual information result")
        self._data = dict(data)
        self.order = _order(data["computed_order"])
        self.arithmetic = data["arithmetic"]
        self.plan_only = data["plan_only"]
        request = data["input"]["renyi_mutual_information"]
        self.indices = tuple(_order(i) for i in request["indices"])
        section = data["renyi_mutual_information"]
        if (not self.indices or min(self.indices) < 2 or len(set(self.indices)) != len(self.indices)
                or self.arithmetic not in ("rational", "floating", "quad")
                or self.order != data["input"]["expansion"]["order"]
                or self.plan_only != request.get("plan_only", False)
                or section["codimension"] != len(request["planes"])
                or not 1 <= section["codimension"] <= data["input"]["model"]["dimension"]
                or set(section.get("coefficients", {})) !=
                (set() if self.plan_only else {str(i) for i in self.indices})):
            raise ValueError("inconsistent thermal Rényi request and result")
        if not self.plan_only:
            for i in self.indices:
                if self.arithmetic == "rational":
                    self.series(i)  # Check canonical fractions and order.
                else:
                    row = section["coefficients"][str(i)]
                    if len(row) != self.order + 1 or not all(map(math.isfinite, row)):
                        raise ValueError("invalid thermal Rényi coefficient or series length")

    def series(self, index=2):
        """Return I_index in beta as a Series, or an ExactSeries for rational arithmetic."""
        from . import ExactSeries
        if self.plan_only:
            raise ValueError("plan_only results have no series")
        index = _order(index, "Rényi index")
        if index not in self.indices:
            raise ValueError(f"Rényi index {index} was not requested")
        section = self["renyi_mutual_information"]
        row = section["coefficients"][str(index)]
        name = f"renyi_mutual_information_{index}"
        norm = section["normalization"]
        if self.arithmetic == "rational":
            return ExactSeries(name, dict(coefficients=row, variable="beta", normalization=norm,
                                          known_order=self.order))
        return Series(row, variable="beta", name=name, normalization=norm)


def coupled(calculation, *, threads=None, progress=None):
    """Run a joint one- and two-particle expansion on a product reference.

    Pass a high_field, ising or local_product calculation. Ising uses the
    full diagonal reference with an optional auxiliary_field counterterm.
    Use interaction clusters and avoid cross-sector resonances. Configure levels
    or grading with add_two_particle() and sources with
    add_dynamical_structure_factor(). Supply momenta later to result.spectrum().
    Only floating, translation-only interaction clusters are supported.
    See docs/python/experimental.md for the assumptions and limitations.
    """
    if not isinstance(calculation, _calculation):
        raise TypeError("pass a high_field, ising or local_product calculation")
    cfg = calculation._request(coupled=True)
    exp = cfg["expansion"]
    if exp["kind"] not in ("high_field", "ising", "local_product") or exp.get("arithmetic") == "rational":
        raise ValueError("coupled requires floating high_field, ising or local_product")
    exp.update(two_particle=True, excitations=True)
    if threads is not None:
        if not _order(threads, "threads"):
            raise ValueError("threads must be positive")
        cfg.setdefault("limits", {})["threads"] = int(threads)
    data = (_quad.call("coupled", native_input(cfg), progress=progress) if _quad.requested(cfg)
            else json.loads(_native.run_json(_dumps(native_input(cfg)), -1, progress, coupled=True)))
    if calculation.layout.grouped:
        data["physical_site_map"] = calculation.site_map()
    result = CoupledResult(data)
    result._physical_handles = tuple(calculation.layout.m._spaces)
    if result.grading_warning:
        warnings.warn(result.grading_warning, UserWarning, stacklevel=2)
    return result


def _table(entries, rows, columns, order, *, conversion=False, hermitian=False):
    table = {}
    for e in entries:
        i, j, delta = ((e["row"], e["single"], e["displacement"]) if conversion
                       else (e["a"], e["b"], e["delta"]))
        if (len(delta) != 3 or any(type(k) is not int for k in (i, j, *delta))
                or not 0 <= i < len(rows) or not 0 <= j < columns):
            raise ValueError("invalid coupled index")
        key = rows[i], j, tuple(delta)
        if key in table or len(e["coefficients"]) != order + 1:
            raise ValueError("duplicate entry or wrong order in coupled table")
        table[key] = tuple(map(_complex_coefficient, e["coefficients"]))
    if hermitian:
        for (a, b, d), c in table.items():
            reverse = table.get((b, a, tuple(-x for x in d)))
            if reverse is None or any(abs(x - y.conjugate()) > 1e-9 * (1 + abs(x))
                                      for x, y in zip(c, reverse)):
                raise ValueError("non-Hermitian coupled hopping")
    return MappingProxyType(table)


class CoupledResult(Mapping):
    """Real-space joint kernels and source amplitudes, indexed by power from zero.

    single_block is the one-to-one part of the joint Hamiltonian. Use
    asymptotic_hopping only for the independent propagation of distant partners.
    conversion[(pair, single, displacement)] is <pair|H_eff|single>, with
    displacement equal to single cell minus pair anchor. The reverse block
    is its Hermitian adjoint. interaction is the residual pair interaction.
    """
    def __init__(self, data):
        if data.get("experimental") != "coupled_v1":
            raise ValueError("expected a saved experimental coupled calculation")
        self._data = dict(data)
        pairs = TwoParticle(data, _coupled=True)
        self.order, self.probes = pairs.order, pairs.probes
        self.pair_types, self.interaction = pairs.pair_types, pairs.interaction
        self.particle_grading, self.grading_warning = pairs.particle_grading, pairs.grading_warning
        block = data["coupled"]
        n = len(pairs.flavor_blocks)
        self.single_block = _table(block["single_block"], range(n), n, self.order, hermitian=True)
        self.asymptotic_hopping = _table(data["asymptotic_hopping"], range(n), n, self.order,
                                         hermitian=True)
        self.conversion = _table(block["conversion"], self.pair_types, n, self.order, conversion=True)
        self.single_amplitudes = MappingProxyType({
            p["name"]: _table(p["transition_amplitudes"], range(n), len(p["components"]), self.order)
            for p in data.get("dynamics", {}).get("probes", [])})
        self.pair_amplitudes = MappingProxyType(dict(zip(self.probes, pairs.transitions)))
        if "physical_site_map" in data:
            self._site_map = data["physical_site_map"]
            if self._site_map["model_sha256"] != _digest(data["input"]["model"]):
                raise ValueError("inconsistent coupled site map")

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def series(self, name):
        """Read a scalar ground-state series."""
        return Result.series(self, name)

    def save(self, path):
        """Save all the kernels, probes and input in a single JSON file."""
        Path(path).write_text(_quad.save(self._data, indent=None) + "\n")

    @classmethod
    def load(cls, path):
        """Read an experimental result without solving the clusters again."""
        return cls(_quad.load_result(Path(path).read_text()))

    def spectrum(self, momenta, *, solver="box", cutoff=None, at=1.0, order=None,
                 mesh=None, max_dimension=None, frequencies=None, eta=None, probes=None,
                 max_mesh=None, tolerance=None, find_poles=None, max_workspace_bytes=None):
        """Evaluate the joint Hamiltonian, keeping coherent single and pair sources.

        Use solver="box" with cutoff for the original open-box spectrum.
        Use solver="green" without a cutoff for projected poles and optional
        broadened intensities. Mesh controls and convergence checks match
        Result.pair_spectrum. The joint expansion itself remains experimental.
        """
        return pairs._spectrum(self, momenta, joint=True, solver=solver, cutoff=cutoff,
                               at=at, order=order, mesh=mesh, max_dimension=max_dimension,
                               frequencies=frequencies, eta=eta, probes=probes, max_mesh=max_mesh,
                               tolerance=tolerance, find_poles=find_poles,
                               max_workspace_bytes=max_workspace_bytes)
