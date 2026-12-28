"""Spatial cuts, state preparations and time-dependent NLCE results."""
from dataclasses import dataclass
import math
from numbers import Real, Complex, Integral

from ._nlce import _nlce, _order_values, _record, NLCEPlan, NLCEResult
from .model import _order, _twice_spin


def _real(x, name):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError(f"expected a finite real {name}")
    return float(x)


def _coherent(n, direction):
    # Highest-weight state along direction, in descending Sz order. Start
    # at the binomial mode to avoid overflow/underflow at large spin.
    x, y, z = direction
    r = math.hypot(x, y, z)
    v = [0j]*(n+1)
    if not x and not y:
        v[0 if z > 0 else n] = 1+0j
        return v
    if z < 0:
        # A pi rotation about x reverses the basis up to a global phase.
        return _coherent(n, (x, -y, -z))[::-1]
    zeta = complex(x/r, y/r)/(1+z/r)
    k = min(n, int((n+1)*(1-z/r)/2))
    v[k] = 1+0j
    for i in range(k, n):
        v[i+1] = v[i]*zeta*math.sqrt((n-i)/(i+1))
    for i in range(k, 0, -1):
        v[i-1] = v[i]/zeta*math.sqrt(i/(n-i+1))
    norm = math.sqrt(math.fsum(abs(x)**2 for x in v))
    return [x/norm for x in v]


@dataclass(frozen=True)
class _spin_product:
    axes: tuple
    uniform: bool

    def compile(self, sites, cap):
        if any(s.get("kind") == "local" for s in sites):
            raise ValueError("use product_state for matrix sites")
        groups = [s.get("spins", [s]) for s in sites]
        count = sum(map(len, groups))
        if not self.uniform and len(self.axes) != count:
            raise ValueError("provide one direction per physical spin")
        axes = iter(self.axes*count if self.uniform else self.axes)
        result = []
        for group in groups:
            v = [1+0j]
            for member in group:
                n = _twice_spin(member["spin"])
                if len(v)*(n+1) > cap:
                    raise ValueError("initial ket exceeds max_local_dimension")
                w = _coherent(n, next(axes))
                v = [b*a for b in w for a in v]
            result.append(v)
        return result


def spin_product(direction):
    """Spin-coherent product, one direction or one per physical spin in cell order.

    Within a block use its constituent order. Directions are normalized.
    """
    axes = tuple(direction)
    uniform = len(axes) == 3 and all(isinstance(x, Real) for x in axes)
    if uniform:
        axes = (axes,)
    rows = []
    for axis in axes:
        v = tuple(_real(x, "spin direction") for x in axis)
        if len(v) != 3 or not 0 < math.hypot(*v) < math.inf:
            raise ValueError("expected a nonzero three-component direction")
        rows.append(v)
    if not rows:
        raise ValueError("missing spin direction")
    return _spin_product(tuple(rows), uniform)


@dataclass(frozen=True)
class _product_state:
    kets: tuple

    def compile(self, sites, cap):
        if len(self.kets) != len(sites):
            raise ValueError("expected one ket per model site")
        for v, s in zip(self.kets, sites):
            dim = (len(s["h0"]) if "h0" in s else
                   math.prod(_twice_spin(m["spin"])+1 for m in s.get("spins", [s])))
            if dim != len(v) or dim > cap:
                raise ValueError("wrong dimension for initial ket or exceeds max_local_dimension")
        return self.kets


def product_state(kets):
    """Normalized pure ket per model site in its original basis, first constituent fastest."""
    rows = []
    for vector in kets:
        v = tuple(vector)
        if (not v or any(isinstance(x, bool) or not isinstance(x, Complex) or
                         not abs(x) <= 1 + 1e-12 for x in v)
                or abs(math.fsum(abs(x)**2 for x in v) - 1) >= 1e-12):
            raise ValueError("expected a normalized finite ket at each site")
        rows.append(tuple(map(complex, v)))
    return _product_state(tuple(rows))


class _prepared(_nlce):
    def __init__(self, model, initial, order, expansion, limits, backend, state, arithmetic):
        super().__init__(model, order, None, None, expansion, False, limits, backend, False,
                         initial_state=True, arithmetic=arithmetic)
        if not isinstance(initial, (_product_state, _spin_product)):
            raise TypeError("use spin_product or product_state for initial")
        cap = self.options.get("limits", {}).get("max_local_dimension", 4096)
        self.exp["state"] = dict(state, initial=initial.compile(self.layout.sites, cap))

    def request(self):
        """Build the initial-state request with the selected expectation values."""
        if set(self.obs) != self._means or self._pairs or self._spatial_pairs or self.sectors or (
                set(self.options) - {"limits", "symmetry"}):
            raise ValueError("use add_expectation only for initial-state NLCE")
        return super().request()

    def describe(self):
        """Summarize the state, cluster scheme, order and named expectations."""
        return (f"{self.exp['state']['kind']}   {self.exp['scheme']['kind']}   "
                f"order {self.exp['order']}\nexpectations: {', '.join(self.obs)}")


def quench_nlce(model, *, initial, times, order, expansion=None, limits=None, backend=None,
                solver="ed", krylov_dimension=None, tolerance=None, max_steps=None, arithmetic=None):
    """Evolve an initial product state under model with hbar=1, at the given real times.

    Use add_expectation for on-site and bond measurements. The time grid
    applies to every cluster, preserving the input order and duplicate times.
    Set arithmetic="double" for binary64 dense diagonalization.
    Choose solver="krylov" for matrix-free evolution. Its defaults are 32
    basis vectors, a target state error of 1e-12 and at most 10000 steps.
    """
    if isinstance(times, Real):
        times = (times,)
    grid = [_real(t, "time") for t in times]
    if not grid:
        raise ValueError("provide a nonempty time grid")
    if solver not in ("ed", "krylov"):
        raise ValueError("quench solver must be 'ed' or 'krylov'")
    if solver == "krylov" and arithmetic == "double":
        raise ValueError("double arithmetic is unavailable for Krylov propagation")
    q = dict(kind="quench", times=grid)
    if krylov_dimension is not None:
        q["krylov_dimension"] = _order(krylov_dimension, "krylov_dimension")
        if q["krylov_dimension"] < 2:
            raise ValueError("krylov_dimension must be at least two")
    if tolerance is not None:
        q["tolerance"] = _real(tolerance, "tolerance")
        if not 0 < q["tolerance"] < 1:
            raise ValueError("tolerance must be strictly between zero and one")
    if max_steps is not None:
        q["max_steps"] = _order(max_steps, "max_steps")
        if not q["max_steps"]:
            raise ValueError("max_steps must be positive")
    if solver != "krylov" and any(x is not None for x in (krylov_dimension, tolerance, max_steps)):
        raise ValueError("Krylov options require solver='krylov'")
    calc = _prepared(model, initial, order, expansion, limits, backend, q, arithmetic)
    calc.exp["solver"] = solver
    return calc


def diagonal_ensemble_nlce(model, *, initial, order, expansion=None, limits=None,
                           backend=None, energy_tolerance=None, arithmetic=None):
    """Dephase the initial product state by finite-cluster energy eigenspace.

    Set arithmetic="double" for binary64 dense diagonalization.
    A nonnegative energy_tolerance sets the absolute resolution in model
    energy units. The default estimates the roundoff floor for each cluster.
    """
    q = dict(kind="diagonal_ensemble")
    if energy_tolerance is not None:
        q["energy_tolerance"] = _real(energy_tolerance, "energy tolerance")
        if q["energy_tolerance"] < 0:
            raise ValueError("energy_tolerance must be nonnegative")
    return _prepared(model, initial, order, expansion, limits, backend, q, arithmetic)


@dataclass(frozen=True)
class _state_values(_order_values):
    orders: tuple
    times: tuple | None
    increments: tuple

    @property
    def real(self):
        return _state_values(self.orders, self.times,
                             tuple(tuple(x.real for x in row) for row in self.increments))

    @property
    def imag(self):
        return _state_values(self.orders, self.times,
                             tuple(tuple(x.imag for x in row) for row in self.increments))

    def _table(self, method, transform):
        return {"method": method, "orders": self.orders, "times": self.times,
                "columns": tuple(transform(col) for col in zip(*self.increments))}


@dataclass(frozen=True)
class _transformed_values:
    method: str
    orders: tuple
    times: tuple | None
    values: tuple
    diagnostics: tuple

    def at_order(self, n):
        """Return the transformed values through physical order n."""
        return self.values[self.orders.index(n)]


class NLCEEntanglement(NLCEResult):
    """Interface entropies with one column per requested index selected by entropy()."""

    _backend = "nlce_entanglement"

    def __init__(self, data):
        super().__init__(data)
        state = data["input"]["expansion"]["state"]
        self.indices = tuple(state["indices"])
        self.codimension = len(state["planes"])

    def entropy(self, index=2):
        """Signed cut contribution in nats, with no division by the site count."""
        return self._grid("entanglement", "cell", self.indices.index(index))


class NLCELogNegativity(NLCEResult):
    """Thermal logarithmic negativity in nats per primitive interface cell."""

    _backend = "nlce_log_negativity"

    def __init__(self, data):
        super().__init__(data)
        state = data["input"]["expansion"]["state"]
        if self.ground_state or state["kind"] != "log_negativity":
            raise ValueError("expected a thermal logarithmic negativity result")
        self.codimension = len(state["planes"])
        for grade, rows in zip(data["plan"]["orders"], data["increments"]):
            selected = [row for row in rows if row["quantity"] == "log_negativity"]
            if (len(selected) != int(bool(grade["translated"])) or
                    any(row["a"] or row["b"] or any(row["delta"]) for row in selected)):
                raise ValueError("missing or invalid NLCE logarithmic negativity")

    @property
    def negativity(self):
        """Logarithmic negativity grid with signed increments and resummations."""
        return self._grid("log_negativity", "cell")

    def at_order(self, n):
        """Bare linked sum through order n, in input temperature order."""
        return self.negativity.at_order(n)


def _cut_planes(planes, dimension):
    cuts = []
    for normal, offset in planes:
        values = list(normal)
        if len(values) != dimension or any(
                isinstance(v, bool) or not isinstance(v, Integral) for v in values):
            raise ValueError("expected an integer plane normal of lattice dimension")
        if (isinstance(offset, bool) or not isinstance(offset, Real)
                or not math.isfinite(offset)):
            raise ValueError("expected a finite real cut offset")
        cuts.append(dict(normal=list(map(int, values)), offset=float(offset)))
    if not cuts:
        raise ValueError("provide at least one cut plane")
    return cuts


def _cut_request(calculation, planes, plan_only, *, thermal):
    name = "log_negativity" if thermal else "renyi_entropy"
    if not isinstance(calculation, _nlce):
        raise TypeError(f"glc.{name} requires a glc.nlce calculation")
    if thermal:
        if not {"temperatures", "betas"}.intersection(calculation.exp):
            raise ValueError("log_negativity requires a thermal NLCE with temperatures or betas")
    elif not calculation.exp.get("ground_state"):
        raise ValueError("entropy requires ground_state=True")
    if not isinstance(plan_only, bool):
        raise TypeError("plan_only must be a boolean")
    if (calculation.obs or calculation.sectors or
            set(calculation.options) - {"limits", "symmetry"}):
        raise ValueError("use a calculation without other measurements")
    cfg = calculation.request()
    cuts = _cut_planes(planes, cfg["model"]["dimension"])
    cfg["expansion"]["plan_only"] = plan_only
    return cfg, cuts


def log_negativity(calculation, *, planes, threads=None, progress=None, plan_only=False):
    """Thermal logarithmic negativity across translated cuts, in nats.

    Supply an unmeasured glc.nlce with temperatures or betas. Each plane is
    a (primitive integer normal, fractional offset) pair, as for renyi_entropy.
    Local blocks must stay intact. One plane gives the interface contribution.
    Multiple planes return the signed edge or corner after face subtraction.
    The Gibbs state includes every degenerate level. Use plan_only=True to
    inspect the partial-transpose dimensions and dense ED workspace.
    """
    import glc
    cfg, cuts = _cut_request(calculation, planes, plan_only, thermal=True)
    cfg["expansion"]["state"] = dict(kind="log_negativity", planes=cuts)
    return glc.run(cfg, threads=threads, progress=progress)


def renyi_entropy(calculation, *, planes, indices=(2,), threads=None, progress=None,
                  plan_only=False):
    """Ground-state Rényi entropy per primitive cell along a spatial cut.

    Each (normal, offset) uses a primitive integer reciprocal normal and
    fractional lattice coordinates. The positive side has normal.r >= offset.
    One plane gives the interface entropy. Two or three give the mean edge
    or corner contribution after subtracting lower-codimension terms.
    Supply an unmeasured glc.nlce calculation with ground_state=True.
    Positive real indices include 1 for the von Neumann entropy.
    Use plan_only=True to inspect the workspace. The logarithm is natural.
    Spin blocks must stay on one side of every translated cut.
    """
    import glc
    cfg, cuts = _cut_request(calculation, planes, plan_only, thermal=False)
    wanted = list(indices)
    if (not wanted or any(isinstance(i, bool) or not isinstance(i, Real) or
                          not math.isfinite(i) or i <= 0 for i in wanted)
            or len(set(wanted)) != len(wanted)):
        raise ValueError("provide distinct positive Rényi indices")
    cfg["expansion"]["state"] = dict(kind="entanglement", planes=cuts,
                                     indices=list(map(float, wanted)))
    return glc.run(cfg, threads=threads, progress=progress)


class _state_result(_record):
    def __init__(self, data):
        super().__init__(data)
        self.order = data["computed_order"]
        self.orders = tuple(row["order"] for row in data["plan"]["orders"])
        cfg = data["input"]
        exp = cfg["expansion"]
        state = exp["state"]
        quench = self._backend == "nlce_quench"
        self.times = tuple(state["times"]) if quench else None
        self.observable_names = tuple(m["name"] for m in cfg.get("observables", ()))
        scheme = exp["scheme"]
        first = 0 if (scheme["kind"] in ("bonds", "units") or
                      scheme.get("ordering") == "arithmetic") else 1
        if ("nlce_" + state["kind"] != self._backend or
                self.orders != tuple(range(first, self.order+1)) or
                len(self.orders) != len(data["increments"]) or
                (quench and not self.times) or
                any(len(row["values"]) != (len(self.times) if quench else 1)
                    for rows in data["increments"] for row in rows)):
            raise ValueError("inconsistent initial-state NLCE grid")

    @property
    def plan(self):
        """Return the cluster plan recorded with this result."""
        data = {k: v for k, v in self.items() if k not in ("increments", "computed_order")}
        return NLCEPlan(dict(data, backend="nlce_plan"))

    def _grid(self, quantity, per, index=0):
        if per not in ("cell", "site"):
            raise ValueError("per must be site or cell")
        divisor = 1 if per == "cell" else self.get("sites_per_cell")
        if not divisor:
            raise ValueError("physical spin count unavailable, use per='cell'")
        increments = []
        for rows, stats in zip(self["increments"], self["plan"]["orders"]):
            row = [r for r in rows if r["quantity"] == quantity and r["a"] == index]
            if not row and not stats["translated"]:
                increments.append((0.,)*(len(self.times) if self.times else 1))
            elif len(row) == 1:
                increments.append(tuple(x/divisor for x, _ in row[0]["values"]))
            else:
                raise ValueError("missing or duplicate NLCE state measurement")
        return _state_values(self.orders, self.times, tuple(increments))

    def expectation(self, name, *, per="site"):
        """Bare sums by order, in input time order or one dephased column."""
        return self._grid("mean", per, self.observable_names.index(name))

    @property
    def energy(self):
        """Energy per site in input time order or a single dephased column."""
        return self._grid("energy", "site")

    @property
    def energy_per_cell(self):
        """Energy per cell in input time order or a single dephased column."""
        return self._grid("energy", "cell")


class QuenchResult(_state_result):
    """Time-dependent numerical cluster sums."""
    _backend = "nlce_quench"


class DiagonalEnsembleResult(_state_result):
    """Dephased numerical cluster sums."""
    _backend = "nlce_diagonal_ensemble"
