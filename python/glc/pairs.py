"""Read pair energies and per-spin weights by probe name at one momentum.

Result.pair_spectrum returns PairSpectrum points with numerical PairLevel
groups. Result.pair_bound_series and Result.isolated_pair_series return
points with PairPole series. Result.pair_weight_series gives the integrated
weight series over the full pair sector.

The points retain dictionary access to the native records. For a single
decoded JSON point, use PairSpectrum(record), PairBoundSeries(record) or
PairWeightSeries(record) according to its source. For a directly selected
family, use Result.isolated_pair_series() on the full saved result.
"""
from dataclasses import dataclass, field
import math

from .measurements import channel_index


def _probe_index(names, probe):
    if not names:
        raise ValueError("pair weights require add_dynamical_structure_factor before running")
    return channel_index(names, probe)


def _weight_series(tensors, index, variable, order):
    from . import Series
    if len(tensors) != order + 1:
        raise ValueError("pair tensor order and coefficient count disagree")
    return Series((t[index][index][0] for t in tensors), variable=variable,
                  normalization="integrated pair weight per spin")


class _SeriesPoint(dict):
    @property
    def probes(self):
        """Names in response tensor order."""
        return tuple(self["probes"])


class PairWeightSeries(_SeriesPoint):
    """The full pair sector at one momentum, through its known product order."""

    def total_weight(self, probe):
        """Integrated weight series, which can extend beyond the amplitude order."""
        index = _probe_index(self["probes"], probe)
        return _weight_series(self["total_tensor_series"], index, self["variable"], self["known_order"])


class PairPole:
    """One accepted multiplet in a formal pair expansion.

    energy is a glc.Series. status classifies the pole at small positive
    coupling. multiplicity counts its states. vector_order and amplitude_order
    describe the underlying expansion. Use weight(name).order for the
    last known power of the residue.
    """

    def __init__(self, pole, probes, energy):
        self.status = pole["status"]
        self.multiplicity = pole["multiplicity"]
        self.vector_order = pole["vector_order"]
        self.amplitude_order = pole.get("amplitude_order")
        self.energy = energy
        self._pole = pole
        self._probes = probes

    def weight(self, probe):
        """Return a glc.Series for the named probe, summed over this multiplet per spin."""
        index = _probe_index(self._probes, probe)
        return _weight_series(self._pole["tensor"], index, self.energy.variable,
                              self._pole["tensor_order"])


class PairBoundSeries(_SeriesPoint):
    """Formal poles across all bare-energy shells at one momentum."""

    @property
    def poles(self):
        """All accepted bound, antibound and in-gap poles, in native order."""
        from . import Series
        poles = []
        for shell in self["shells"]:
            for pole in shell["poles"]:
                energy = Series(pole["energy"], variable=self["variable"],
                                normalization="pair excitation energy")
                poles.append(PairPole(pole, self["probes"], energy))
        return tuple(poles)

    @property
    def bound_states(self):
        """Accepted poles below the continuum for small positive coupling."""
        return tuple(p for p in self.poles if p.status == "bound")


class IsolatedPairSeries(PairBoundSeries):
    """A directly selected family at one saved momentum.

    The parent Result supplies the probe names and the series referenced
    by this point. Use result.isolated_pair_series() to read these points.
    """

    def __init__(self, point, result):
        super().__init__(point)
        self._result = result

    @property
    def probes(self):
        """Names of the dynamical probes in the selected family."""
        return tuple(p["name"] for p in self._result["isolated_pair"].get("probes", ()))

    @property
    def poles(self):
        """Return the family's PairPole objects in saved order."""
        return tuple(PairPole(p, self.probes, self._result.series(p["series_key"]))
                     for p in self["poles"])

    def total_weight(self, probe):
        """Return the per-spin glc.Series summed over the whole selected family."""
        index = _probe_index(self.probes, probe)
        return self._result.series(self["weight_series_keys"][index])


@dataclass(frozen=True)
class PairLevel:
    """One energy group at a fixed coupling.

    energy is the numerical group energy. multiplicity counts its states.
    status is bound, antibound, in_gap, continuum or unresolved. candidates
    holds the native exterior-level diagnostics for the group's members.
    """

    energy: float
    multiplicity: int
    status: str
    candidates: tuple = field(repr=False)
    _probes: tuple = field(repr=False)
    _tensor: list | None = field(repr=False)

    def weight(self, probe):
        """Per-spin weight summed over the degenerate group."""
        index = _probe_index(self._probes, probe)
        return self._tensor[index][index][0]


def _groups_without_probes(energies):
    # The native tolerance uses the maximum absolute row sum of H.
    # Without response projectors only its lower bound, the spectral
    # radius, is recoverable. Group conservatively from the first level.
    tol = 1e-11 * (1 + max(map(abs, energies), default=0.))
    first = 0
    while first < len(energies):
        last = first + 1
        while last < len(energies) and energies[last] - energies[first] <= tol:
            last += 1
        yield dict(first=first, multiplicity=last-first, energy=energies[first])
        first = last


class PairSpectrum(dict):
    """Open-box pair levels and named intensities at one momentum and coupling.

    Use point["continuum"] for energy intervals and point.continuum_weight(name)
    for the integrated scattering weight. The raw complex tensors and sum-rule
    residual remain available in point["response"] when probes were supplied.
    """

    @property
    def probes(self):
        """Names in response tensor order."""
        return tuple(self.get("response", {}).get("probes", ()))

    @property
    def levels(self):
        """Return a tuple of PairLevel groups, counting each multiplet once."""
        by_index = {c["box_index"]: c for c in self["candidates"]}
        groups = (self["response"]["groups"] if "response" in self
                  else _groups_without_probes(self["box_energies"]))
        probes = self.probes
        levels = []
        for group in groups:
            first, count = group["first"], group["multiplicity"]
            candidates = tuple(by_index[i] for i in range(first, first + count) if i in by_index)
            # A summed projector cannot be divided between conflicting labels.
            if not candidates:
                status = "continuum"
            elif len(candidates) == count and len({c["status"] for c in candidates}) == 1:
                status = candidates[0]["status"]
            else:
                status = "unresolved"
            levels.append(PairLevel(group["energy"], count, status, candidates,
                                    probes, group.get("tensor")))
        return tuple(levels)

    @property
    def poles(self):
        """Resolved isolated groups, including antibound and in-gap levels."""
        return tuple(g for g in self.levels if g.status in ("bound", "antibound", "in_gap"))

    @property
    def bound_states(self):
        """Resolved groups below the scattering intervals."""
        return tuple(g for g in self.levels if g.status == "bound")

    @property
    def unresolved(self):
        """Exterior candidates failing isolation checks and mixed groups."""
        return tuple(g for g in self.levels if g.status == "unresolved")

    def total_weight(self, probe):
        """Integrated weight of the entire retained pair sector per spin."""
        index = _probe_index(self.probes, probe)
        return self["response"]["total_tensor"][index][index][0]

    def continuum_weight(self, probe):
        """Sum scattering groups only, excluding every pole and unresolved group."""
        index = _probe_index(self.probes, probe)
        return math.fsum(weight for _, weight in self._scattering_lines(index))

    def _scattering_lines(self, index):
        return [(g.energy, g._tensor[index][index][0]) for g in self.levels
                if g.status == "continuum"]

    def spectrum(self, probe, *, scattering_only=False):
        """Return a list of per-spin intensities in the supplied frequency order.

        Pass frequencies and eta together to Result.pair_spectrum first.

        The total is the native structure factor. For scattering alone, sum
        only the selected groups to avoid cancelling a strong isolated line.
        """
        if not isinstance(scattering_only, bool):
            raise ValueError("scattering_only must be Boolean")
        index = _probe_index(self.probes, probe)
        response = self["response"]
        if "frequencies" not in response:
            raise ValueError("pass frequencies and eta to pair_spectrum for a broadened spectrum")
        if not scattering_only:
            return [t[index][index][0] for t in response["structure_factor"]]
        eta = response["eta"]
        lines = self._scattering_lines(index)
        values = []
        for omega in response["frequencies"]:
            terms = []
            for energy, weight in lines:
                x = (omega - energy) / eta
                terms.append(weight / (math.pi * eta * (1 + x*x)))
            values.append(math.fsum(terms))
        return values
