"""One-particle levels, integrated weights and formal band branches."""
from dataclasses import dataclass, field
import math

from .geometry import _vec
from .measurements import channel_index


def _probe_index(names, probe):
    if not names:
        raise ValueError("one-particle weights require add_dynamical_structure_factor before running")
    return channel_index(names, probe)


def saved_weight(result, probe, momentum):
    points = result.get("dynamics", {}).get("momenta", ())
    q = _vec(momentum)
    matches = [point for point in points if _vec(point["q"]) == q]
    if not matches:
        raise ValueError("no saved weight at this momentum, use spectrum() with saved probes")
    if len(matches) != 1:
        raise ValueError("ambiguous momentum, multiple saved points have these coordinates")
    channel = Spectrum(matches[0])._channel(probe)
    return result.series(channel["series_key"])


@dataclass(frozen=True)
class Level:
    """A one-particle multiplet at fixed coupling, with zero-based band indices."""

    energy: float
    bands: tuple
    _probes: tuple = field(repr=False)
    _tensor: list | None = field(repr=False)

    @property
    def multiplicity(self):
        """Number of bands in the group."""
        return len(self.bands)

    def weight(self, probe):
        """Named diagonal weight summed over the entire group."""
        index = _probe_index(self._probes, probe)
        return self._tensor[index][index][0]


def _energy_groups(energies):
    # Without amplitudes the native spectrum omits projectors. Use the
    # same tolerance relative to the largest absolute energy as spectrum_json.
    tolerance = 1e-10 * max(map(abs, energies), default=0.)
    first = 0
    while first < len(energies):
        end = first + 1
        while end < len(energies) and abs(energies[end] - energies[first]) <= tolerance:
            end += 1
        yield {"bands": range(first, end)}
        first = end


class Spectrum(dict):
    """One momentum from Result.spectrum, retaining all native dictionary keys."""

    @property
    def probes(self):
        """Probe names in tensor order."""
        return tuple(p["name"] for p in self.get("probes", ()))

    def _channel(self, probe):
        index = _probe_index(self.probes, probe)
        return self["probes"][index]

    @property
    def levels(self):
        """Energy groups in band order, counting each degenerate subspace once."""
        energies = self["energies"]
        groups = self.get("degenerate_groups", _energy_groups(energies))
        probes = self.probes
        return tuple(Level(energies[g["bands"][0]], tuple(g["bands"]), probes,
                           g.get("summed_tensor")) for g in groups)

    def total_weight(self, probe):
        """Sum the named weights at this coupling over all one-particle levels."""
        return math.fsum(level.weight(probe) for level in self.levels)

    def total_weight_series(self, probe):
        """Return the formal integrated weight at this momentum through its known order."""
        from . import Series
        channel = self._channel(probe)
        return Series._from_entry(channel["total_weight_series"], channel.get("series_key", ""))


class Branch(dict):
    """One formal band branch. Keep its degeneracy and any crossing explicit."""

    @property
    def multiplicity(self):
        """Number of levels sharing this Taylor expansion."""
        return self["multiplicity"]

    @property
    def energy(self):
        """Excitation energy as a Series."""
        from . import Series
        return Series(self["energy"], variable="lambda", normalization="excitation energy")

    @property
    def slope(self):
        """Directional first derivative Series, or None without a resolved direction."""
        from . import Series
        if "slope" in self:
            return Series(self["slope"], variable="lambda", normalization="dE/dt")

    @property
    def curvature(self):
        """Directional second derivative Series, or None without a resolved direction."""
        from . import Series
        if "curvature" in self:
            return Series(self["curvature"], variable="lambda", normalization="d2E/dt2")
