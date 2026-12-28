"""Fixed-temperature expansion of a product of finite quantum blocks."""

import json
import math
from collections.abc import Mapping
from numbers import Real
from pathlib import Path

from . import Series, _order
from .calculations import local_product
from ._nlce import _grid


def strong_coupling(m, *, order, temperatures=None, betas=None, blocks=None,
                    strong=None, block_origins=None, reference_exchanges=None,
                    algorithm="auto", limits=None):
    """Expand H0 + lambda V at fixed temperature using all local levels.

    Supply the same block partition as for local_product. Choose either
    temperatures or betas. Attach one block-local field with add_observable
    to request its mean and static susceptibility. The dense algorithm is
    a reference method for small clusters. Automatic selection uses
    "zeeman" for individual spins in local fields with bilinear exchange
    and an optional spin or moment source, and "paths" otherwise.
    The fields may have different sizes and axes.

    Both trace algorithms select two-crossing factorizations and dense
    polynomial supports automatically. The limits thermal_two_cuts and
    thermal_dense_supports accept "auto", "off" or "force". Use at most
    one "force" and inspect the per-support counters in the result.
    """
    if (temperatures is None) == (betas is None):
        raise ValueError("specify temperatures or betas")
    if algorithm not in ("auto", "paths", "dense", "zeeman"):
        raise ValueError("expected auto, paths, dense or zeeman")
    if _order(order) > 10:
        raise ValueError("strong_coupling supports orders 0 through 10")
    base = local_product(m, order=order, blocks=blocks, strong=strong,
                         block_origins=block_origins, reference_exchanges=reference_exchanges,
                         limits=limits)
    base.exp.update(kind="strong_coupling", algorithm=algorithm)
    if temperatures is not None:
        base.exp["temperatures"] = _grid(temperatures, True)
    else:
        base.exp["betas"] = _grid(betas, False)
    return _StrongCalculation(base)


class _StrongCalculation:
    def __init__(self, base):
        self._base = base

    def add_observable(self, name, op):
        """Add the Hermitian source -s Q to the physical Hamiltonian."""
        self._base.add_observable(name, op)

    def request(self):
        """Return the native request, including the temperature grid and source."""
        return self._base.request()

    def site_map(self):
        """Map the original physical sites to the reference blocks."""
        return self._base.site_map()

    def run(self, *, threads=None, progress=None):
        """Compute the lambda series at each grid point and return a StrongCouplingResult."""
        from . import run
        return run(self.request(), threads=threads, progress=progress)


class _Grid:
    def __init__(self, result, name, per):
        divisor = 1 if per == "cell" else result["spins_per_cell"]
        if per not in ("cell", "site") or not divisor:
            raise ValueError("use per='cell' or per='site' with a known physical spin count")
        self.name, self.per = name, per
        self.betas = result.betas
        self.temperatures = result.temperatures
        self.order = result.order
        self.coefficients = tuple(tuple(None if x is None else x/divisor for x in row)
                                  for row in result["coefficients"][name])

    def series(self, *, index):
        """Return a lambda series for one input temperature."""
        index = _order(index, "index")
        col = [row[index] for row in self.coefficients]
        if col[0] is None:
            raise ValueError("free energy is undefined at beta=0")
        return Series(col, variable="lambda", name=self.name, normalization=self.per)

    def evaluate(self, x, *, order=None):
        """Partial sums in input order. Free energy at beta zero gives None."""
        n = self.order if order is None else _order(order)
        if n > self.order:
            raise ValueError("requested order exceeds computed series")
        if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
            raise ValueError("expected a finite coupling")
        return tuple(None if col[0] is None else
                     math.fsum(v*x**k for k, v in enumerate(col))
                     for col in zip(*self.coefficients[:n+1]))


class StrongCouplingResult(Mapping):
    """Lambda coefficients indexed by power, then by input temperature.

    Quantities default to one primitive cell. Use per="site" to divide
    by the number of physical spins. For example, r.energy(per="site")
    returns a grid. Its series(index=i) selects the i-th input temperature
    and evaluate(1.) gives the physical partial sum at every temperature.
    """

    def __init__(self, data):
        if data.get("backend") != "strong_coupling" or data.get("experimental") != "strong_coupling_v1":
            raise ValueError("expected a thermal strong-coupling result")
        self._data = data
        self.order = _order(data["order"])
        self.betas = tuple(_grid(data["betas"], False))
        self.temperatures = tuple(data["temperatures"])
        if len(self.betas) != len(self.temperatures) or self.order > 10:
            raise ValueError("invalid strong coupling grid")
        for b, t in zip(self.betas, self.temperatures):
            if (b == 0 and t is not None) or (b and (t is None or not math.isclose(b*t, 1))):
                raise ValueError("inconsistent temperature grid")
        self._source = data["input"].get("observable")
        names = {"log_partition", "free_energy", "energy", "entropy", "heat_capacity"}
        if self._source:
            names.update(("expectation", "susceptibility"))
        if set(data["coefficients"]) != names:
            raise ValueError("incomplete strong coupling result")
        for name, rows in data["coefficients"].items():
            if len(rows) != self.order+1 or any(len(row) != len(self.betas) for row in rows):
                raise ValueError("incorrect coefficient dimensions")
            for row in rows:
                for b, value in zip(self.betas, row):
                    if name == "free_energy" and not b:
                        if value is None:
                            continue
                    elif isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
                        continue
                    raise ValueError("invalid coefficient")

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def save(self, path):
        """Save the temperature grid, coefficients and native input together as JSON."""
        Path(path).write_text(json.dumps(self._data, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        """Read a saved strong-coupling result and validate the coefficient grid."""
        return cls(json.loads(Path(path).read_text()))

    def log_partition(self, *, per="cell"):
        """Return the series for the natural logarithm of the partition function."""
        return _Grid(self, "log_partition", per)

    def free_energy(self, *, per="cell"):
        """Return the free energy grid. At beta zero evaluate() gives None and series() raises ValueError."""
        return _Grid(self, "free_energy", per)

    def energy(self, *, per="cell"):
        """Return the internal energy grid per cell or site."""
        return _Grid(self, "energy", per)

    def entropy(self, *, per="cell"):
        """Return the entropy grid in units of k_B per cell or site."""
        return _Grid(self, "entropy", per)

    def heat_capacity(self, *, per="cell"):
        """Return the heat capacity grid in units of k_B per cell or site."""
        return _Grid(self, "heat_capacity", per)

    def _measured(self, quantity, name, per):
        if not self._source or name != self._source.get("name", self._source.get("kind", "components")):
            raise ValueError("source was not measured")
        return _Grid(self, quantity, per)

    def expectation(self, name, *, per="cell"):
        """Return the mean of the named source operator per cell or site."""
        return self._measured("expectation", name, per)

    def susceptibility(self, name, *, per="cell"):
        """Return the static susceptibility of the named source per cell or site."""
        return self._measured("susceptibility", name, per)
