"""Quantum numerical linked-cluster expansions.

Schemes describe geometry only. Their compiled form is ordinary JSON, so a
saved request needs neither the original Python handles nor a tiling search.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
import json
import math
import cmath
from numbers import Real
from pathlib import Path

from .calculations import _calculation
from .geometry import _bond, _image, _site, _shift
from .measurements import _check_real
from .model import _order
from ._sequence import _euler, _prefix, _sum, _wynn

_ZERO = (0, 0, 0)


@dataclass(frozen=True)
class _scheme:
    kind: str
    templates: tuple = ()
    bonds: tuple = ()
    seed: tuple = ()
    vertices: int = 0
    ordering: str = "area"
    remaining: str = "error"

    def __post_init__(self):
        if self.remaining not in ("bonds", "error"):
            raise ValueError("remaining must be 'error' or 'bonds'")
        if self.ordering not in ("area", "extent", "arithmetic"):
            raise ValueError("ordering must be 'area', 'extent' or 'arithmetic'")


def sites():
    """Connected model sites with every internal interaction, including further neighbours."""
    return _scheme("sites")


def bonds():
    """Selected physical links with the isolated-site contribution at order zero."""
    return _scheme("bonds")


def cells():
    """Connected translation cells with every internal interaction."""
    return _scheme("cells")


def rectangles(*, ordering="area"):
    """Open boxes of cells. Order by volume, longest side or sum of (side - 1)."""
    return _scheme("rectangles", ordering=ordering)


@dataclass(frozen=True)
class _unit:
    links: tuple


def unit(*, links):
    """A repeated connected group of placed endpoint pairs, e.g. (a, a.at([1]))."""
    return _unit(tuple(tuple(pair) for pair in links))


def units(templates, *, remaining="error"):
    """Give each link one owner. Site lists include all internal declared links."""
    entries = tuple(x if isinstance(x, _unit) else tuple(x) for x in templates)
    if not entries:
        raise ValueError("empty unit cover")
    return _scheme("units", templates=entries, remaining=remaining)


def simplices(k, *, bonds, remaining="error"):
    """Find every k-clique of the supplied periodic links and check single coverage."""
    k = _order(k, "number of vertices")
    if k < 2:
        raise ValueError("a simplex needs at least two vertices")
    return _scheme("units", vertices=k, bonds=tuple(bonds), remaining=remaining)


def tiles(seed, *, bonds, remaining="error"):
    """Find all induced occurrences of a connected pattern in periodic links."""
    seed = tuple(seed)
    if len(seed) < 2:
        raise ValueError("a tile needs at least two distinct sites")
    return _scheme("units", seed=seed, bonds=tuple(bonds), remaining=remaining)


def _translate(v, origin):
    return v[0], tuple(a+b for a, b in zip(v[1], origin))


def _relative(a, b):
    return tuple(j-i for i, j in zip(a, b))


def _link(a, b):
    return min((a[0], b[0], _relative(a[1], b[1])),
               (b[0], a[0], _relative(b[1], a[1])))


def _normalize(edges):
    edges = tuple(sorted(tuple(sorted(e)) for e in edges))
    if not edges:
        raise ValueError("an expansion unit has no links")
    shift = _relative(edges[0][0][1], _ZERO)
    return tuple((_translate(a, shift), _translate(b, shift)) for a, b in edges)


def _discover(scheme, vertex, declared):
    links = set()
    for b in scheme.bonds:
        b = getattr(b, "bond", b)
        if not isinstance(b, _bond):
            raise TypeError("discovery needs periodic bonds or exchange handles")
        link = _link(vertex(b.a), _translate(vertex(b.b), b.shift))
        if link not in declared:
            raise ValueError(f"discovery uses an undeclared link {link}")
        if link in links:
            raise ValueError(f"duplicate discovery link {link}")
        links.add(link)
    if not links:
        raise ValueError("empty bond collection for unit discovery")
    adjacent = {}
    for a, b, shift in links:
        adjacent.setdefault(a, set()).add((b, shift))
        adjacent.setdefault(b, set()).add((a, _relative(shift, _ZERO)))
    # Choose a connected prefix for every search depth. The full pattern
    # check forbids an unintended chord and tests closure in the lifted graph.
    if scheme.seed:
        pool = set(map(vertex, scheme.seed))
        if len(pool) != len(scheme.seed):
            raise ValueError("repeated site in tile seed")
        ordered = [min(pool)]
        pool.remove(ordered[0])
        while pool:
            candidates = [v for v in pool if any(_link(v, u) in links for u in ordered)]
            if not candidates:
                raise ValueError("disconnected tile seed")
            ordered.append(min(candidates))
            pool.remove(ordered[-1])
        n = len(ordered)
    else:
        n = scheme.vertices
        if n > 1 + max(map(len, adjacent.values())):
            raise ValueError("no such simplex in the selected links")
    edges = {(i, j) for i, j in combinations(range(n), 2)
             if not scheme.seed or _link(ordered[i], ordered[j]) in links}
    found = set()
    attempts = 0

    def extend(images):
        nonlocal attempts
        m = len(images)
        if m == n:
            found.add(_normalize((images[i], images[j]) for i, j in edges))
            return
        root = images[next(i for i in range(m) if (i, m) in edges)]
        for u in adjacent[root[0]]:
            attempts += 1
            if attempts > 1_000_000:
                raise ValueError("too many discovery candidates, specify explicit units")
            v = _translate(u, root[1])
            if v in images or (not scheme.seed and v <= images[-1]):
                continue
            if all((_link(w, v) in links) == ((i, m) in edges) for i, w in enumerate(images)):
                extend(images + [v])

    for a in sorted(adjacent):
        extend([(a, _ZERO)])
    for link in sorted(links):
        owners = sum(_link(*e) == link for u in found for e in u)
        if owners != 1:
            raise ValueError(f"discovery link {link} has {owners} owners, specify a unique cover")
    return found


def _compile(scheme, layout):
    if not isinstance(scheme, _scheme):
        raise TypeError("expansion must be an NLCE scheme")
    if scheme.kind == "rectangles":
        return dict(kind="rectangles", ordering=scheme.ordering)
    if scheme.kind != "units":
        return dict(kind=scheme.kind)
    labels = {s: i for i, s in enumerate(layout.m._spaces)}

    def vertex(x):
        if isinstance(x, _image):
            s, shift = x.site, x.shift
        else:
            s, shift = x, _ZERO
        if not isinstance(s, _site) or s not in labels:
            raise ValueError("foreign site in unit")
        return labels[s], shift

    declared = set()
    for name in ("bonds", "products"):
        for b in layout.data.get(name, []):
            a, c = (b["a"], _ZERO), (b["b"], _shift(b["delta"], layout.m.cell.dimension))
            if a != c:
                declared.add(_link(a, c))
    if scheme.templates:
        templates = []
        for u in scheme.templates:
            if isinstance(u, _unit):
                edges = [(vertex(a), vertex(b)) for a, b in u.links]
            else:
                vertices = list(map(vertex, u))
                if len(set(vertices)) != len(vertices):
                    raise ValueError("repeated site in unit")
                edges = [(a, b) for a, b in combinations(vertices, 2) if _link(a, b) in declared]
                if set(vertices) != {x for e in edges for x in e}:
                    raise ValueError("isolated vertex in unit")
            templates.append(_normalize(edges))
    else:
        templates = _discover(scheme, vertex, declared)
    owned = set()
    for u in templates:
        for e in u:
            key = _link(*e)
            if key not in declared or key in owned:
                raise ValueError(f"undeclared or multiply owned link {key}")
            owned.add(key)
    if scheme.remaining == "error" and owned != declared:
        raise ValueError(f"uncovered link {min(declared-owned)}, use remaining='bonds' for mixed units")
    return dict(kind="units", units=sorted(templates), remaining=scheme.remaining)


def _grid(values, positive):
    if isinstance(values, Real):
        values = (values,)
    grid = []
    for x in values:
        if (not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x)
                or x < 0 or (positive and x == 0)):
            raise ValueError("NLCE needs finite T > 0 or beta >= 0")
        grid.append(float(x))
    if not grid:
        raise ValueError("empty temperature grid")
    return grid


def _time_grid(times):
    if isinstance(times, Real):
        times = (times,)
    grid = []
    for t in times:
        if isinstance(t, bool) or not isinstance(t, Real) or not math.isfinite(t):
            raise ValueError("expected finite real times")
        grid.append(float(t))
    if not grid:
        raise ValueError("empty time grid")
    return grid


def _time_pairs(names, pairs):
    selected = []
    seen = set()
    for item in pairs:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not all(
                isinstance(x, str) and x in names for x in item):
            raise ValueError("expected ordered pairs of time probe names")
        pair = tuple(item)
        if pair in seen:
            raise ValueError("duplicate ordered time correlation pair")
        seen.add(pair)
        selected.append(pair)
    if not selected:
        raise ValueError("expected at least one time correlation pair")
    return tuple(selected)


class _nlce(_calculation):
    def __init__(self, model, order, temperatures, betas, expansion, symmetry, limits, backend, ground_state, *,
                 initial_state=False, arithmetic=None):
        super().__init__(model, "high_temperature", order=order, symmetry=symmetry,
                         limits=limits, backend=backend)
        if arithmetic is not None:
            if arithmetic not in ("floating", "double"):
                raise ValueError("NLCE arithmetic must be 'floating' or 'double'")
            self.exp["arithmetic"] = arithmetic
        if self.classical:
            raise ValueError("NLCE requires quantum sites")
        if type(ground_state) is not bool:
            raise TypeError("ground_state must be a boolean")
        if ground_state:
            if temperatures is not None or betas is not None:
                raise ValueError("ground_state=True excludes temperatures and betas")
            self.exp["ground_state"] = True
        elif not initial_state and (temperatures is None) == (betas is None):
            raise ValueError("supply temperatures or betas")
        self.kind = self.exp["kind"] = "nlce"
        scheme = sites() if expansion is None else expansion
        self.exp["scheme"] = _compile(scheme, self.layout)
        if order == 0 and (scheme.kind in ("sites", "cells") or
                           scheme.kind == "rectangles" and scheme.ordering != "arithmetic"):
            raise ValueError("order must be positive for this NLCE scheme")
        if ground_state or initial_state:
            return
        if temperatures is None:
            self.exp["betas"] = _grid(betas, False)
        else:
            self.exp["temperatures"] = _grid(temperatures, True)

    def set_charge_sweep(self, source, shifts):
        """Trace H - shift * Q for each shift and every input temperature.

        First register Q by name with add_observable or add_expectation.
        All measured operators must be conserved real diagonal sums on each
        finite cluster. Planning and solving check this before any ED.
        The output iterates shifts first, then temperatures within each shift.
        """
        if self.exp.get("ground_state") or not ("betas" in self.exp or "temperatures" in self.exp):
            raise ValueError("charge sweep requires thermal equilibrium")
        if not isinstance(source, str) or source not in self.obs:
            raise ValueError("register the charge sweep source as an observable first")
        if "charge_sweep" in self.exp:
            raise ValueError("charge sweep already specified")
        if isinstance(shifts, Real):
            shifts = (shifts,)
        grid = []
        for x in shifts:
            if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
                raise ValueError("expected finite real charge shifts")
            grid.append(float(x))
        if not grid:
            raise ValueError("empty charge sweep")
        self.exp["charge_sweep"] = dict(source=source, shifts=grid)

    def add_time_correlations(self, probes, *, times, pairs=None):
        """Measure ordered connected <A†(t) B(0)> at zero momentum and one beta.

        Supply a mapping of probe names to operators. Each probe is summed
        over its placements in the open cluster. By default measure each
        autocorrelation. Otherwise supply ordered pairs of names. The time
        grid can include zero, negative values and duplicates, with hbar=1.
        This is an equilibrium measurement, independent of static susceptibility.
        """
        if len(self.exp.get("betas", self.exp.get("temperatures", ()))) != 1:
            raise ValueError("time correlations require one equilibrium temperature or beta")
        if not isinstance(probes, Mapping) or not probes:
            raise ValueError("expected a nonempty mapping of named time probes")
        if pairs is None:
            pairs = [(name, name) for name in probes]
        self._probes("time_correlations", probes, times=_time_grid(times),
                     pairs=_time_pairs(probes, pairs))

    def add_frequency_moments(self, *args, **kwargs):
        raise ValueError("frequency moments are unavailable in NLCE")

    def describe(self):
        """Summarize the cluster scheme, requested order, solver and probes."""
        task = (f"ground state ({self.exp.get('solver', 'auto')})"
                if self.exp.get("ground_state") else "full ED")
        if "charge_sweep" in self.exp:
            sweep = self.exp["charge_sweep"]
            task += f"   {len(sweep['shifts'])} shifts of {sweep['source']}"
        if "time_correlations" in self.options:
            q = self.options["time_correlations"]
            task += f"   {len(q['pairs'])} ordered pairs at {len(q['times'])} times (q=0)"
        return (f"nlce   {self.exp['scheme']['kind']}   order {self.exp['order']}   {task}\n"
                f"observables: {', '.join(self.obs)}")

    def plan(self, *, threads=None, progress=None):
        """Enumerate, count and bound the ED workspaces without diagonalizing."""
        import glc
        request = self.request()
        request["expansion"]["plan_only"] = True
        return glc.run(request, threads=threads, progress=progress)


def nlce(model, *, order, temperatures=None, betas=None, expansion=None,
         symmetry=None, limits=None, backend=None, solver="auto", ground_state=False,
         arithmetic=None, dense_solver="auto"):
    """Quantum NLCE by open-cluster diagonalization.

    Supply temperatures in energy units or inverse temperatures (including zero).
    Alternatively set ground_state=True for a unique ground state on every cluster.
    With XDiag enabled, "auto" can iterate large ground-state sectors for
    energies, means and equal-time correlations. Use "ed" to force dense
    solves or "xdiag" to require the optional backend for eligible sectors.
    Set arithmetic="double" for binary64 dense ED and projected Gibbs products.
    For double thermal ED, dense_solver="auto" tries optional CUDA on large
    blocks, then the CPU policy (sequential oneMKL when suitable, else Eigen).
    Select "cpu" to bypass CUDA or require "eigen", "mkl" or "cuda" explicitly.
    For spin models, symmetry={"action": "axial"} rotates probes with the
    lattice. Use symmetry={"action": "spin_space"} to infer a common spin
    rotation for each spatial map. Both accept "antiunitary": True to also
    try improper maps and "frames" for local axes, one 3x3 matrix per
    physical spin with the local axes as columns in the common frame.
    The default "floating" uses extended precision where available. Trace sums
    and linked subtraction retain that precision with either setting.
    At a single temperature or beta, use add_time_correlations for ordered
    connected equilibrium traces at zero momentum.
    Use set_charge_sweep(name, shifts) to reuse each spectrum for H - shift * Q
    when the named charge and all other observables are conserved diagonal sums.
    For thermal susceptibility and equilibrium time correlations, the default
    summation is "auto". To check a grid against direct summation, pass
    limits={"nlce_kubo_sum": "direct"} or limits={"nlce_time_sum": "direct"}.
    Kubo also accepts "regrouped". Time traces accept "moments" on arbitrary
    grids and "recurrence" on regular grids. Inspect result.plan.orders for
    the methods used after diagonalization.

    The support memory budget applies even with no cluster count cap.
    To add a cap, set limits={"max_clusters": 100_000}.
    Call plan() for cluster counts and memory estimates before diagonalization.
    Call run() to compute an NLCEResult. For example, result.energy.at_order(n)
    gives the partial sums through n in the input temperature order.
    The default expansion counts connected model sites. Use bonds(), cells(),
    rectangles(), units(), tiles() or simplices() to choose another scheme.
    """
    if solver not in ("auto", "ed", "xdiag"):
        raise ValueError("NLCE solver must be 'auto', 'ed' or 'xdiag'")
    if solver == "xdiag" and not ground_state:
        raise ValueError("XDiag requires ground_state=True")
    calc = _nlce(model, order, temperatures, betas, expansion, symmetry, limits, backend,
                 ground_state, arithmetic=arithmetic)
    if dense_solver not in ("auto", "cpu", "eigen", "mkl", "cuda"):
        raise ValueError("dense_solver must be 'auto', 'cpu', 'eigen', 'mkl' or 'cuda'")
    if dense_solver != "auto":
        calc.exp["dense_solver"] = dense_solver
    if solver != "auto":
        calc.exp["solver"] = solver
    return calc

class _order_values:
    @property
    def values(self):
        """Partial sums in physical order, with one column per grid point."""
        return tuple(zip(*(_prefix(col) for col in zip(*self.increments))))

    def at_order(self, n):
        """Return the partial sum for every grid point at the specified order."""
        return self.values[self.orders.index(n)]

    def wynn_table(self, *, cycles=None, parity=None):
        """One Wynn table per grid point, using physical order labels."""
        return self._table("wynn", lambda col: _wynn(_prefix(col), self.orders, cycles, parity))

    def wynn(self, *, cycles=1, parity=None):
        """Return one curve per final order. Singular estimates have value None."""
        return _curves(self.wynn_table(cycles=_order(cycles, "cycles"), parity=parity))

    def euler_table(self, *, start=None, parity=None):
        """One Euler table per grid point. Compare all starts when start is omitted."""
        return self._table("euler", lambda col: _euler(col, self.orders, start, parity))

    def euler(self, *, start, parity=None):
        """Transform the tail beginning at physical order start, inclusive."""
        return _curves(self.euler_table(start=_order(start, "start"), parity=parity))

    def _graded(self, col):
        # Site and cell sums have no constant term. Bond and unit sums do.
        if any(x.imag for x in col):
            raise ValueError("Padé requires real increments. Use .real or .imag explicitly")
        return [0.]*self.orders[0] + [x.real for x in col]

    def pade_table(self, *, max_degree=6):
        """Screen real auxiliary series at z=1 using the standard glc.pade_table."""
        from . import pade_table
        return self._table("pade", lambda col: pade_table(self._graded(col), at=1.,
                                                         max_degree=max_degree))

    def pade(self, numerator_order, denominator_order):
        """Return one real [m/n] curve at z=1. Ineligible entries have value None."""
        from . import _pade_row, _series
        m, n = _order(numerator_order), _order(denominator_order)
        if m+n not in self.orders:
            raise ValueError("Padé requires a known NLCE order m+n")

        def fit(col):
            inputs = self.orders[:self.orders.index(m+n)+1]
            row = _pade_row(_series(self._graded(col[:len(inputs)])), m, n, 1., False)
            row.update(order=m+n, input_orders=inputs)
            row.setdefault("eligible", False)
            if not row["eligible"]:
                row.setdefault("reason", "ineligible Padé fit, inspect pole and condition flags")
            return {"approximants": [row]}
        return _curves(self._table("pade", fit))


@dataclass(frozen=True)
class _grid_values(_order_values):
    """Bare partial sums and increments, indexed by order then grid point."""
    orders: tuple
    temperatures: tuple
    betas: tuple
    increments: tuple

    def _table(self, method, transform):
        tables = tuple(transform(column) for column in zip(*self.increments))
        return {"method": method, "orders": self.orders, "temperatures": self.temperatures,
                "betas": self.betas, "columns": tables}

    @property
    def real(self):
        """Real part of every increment, before transformation."""
        return _grid_values(self.orders, self.temperatures, self.betas,
                            tuple(tuple(x.real for x in row) for row in self.increments))

    @property
    def imag(self):
        """Imaginary part of every increment, before transformation."""
        return _grid_values(self.orders, self.temperatures, self.betas,
                            tuple(tuple(x.imag for x in row) for row in self.increments))


@dataclass(frozen=True)
class _transformed_grid:
    method: str
    orders: tuple
    temperatures: tuple
    betas: tuple
    values: tuple
    diagnostics: tuple

    def at_order(self, n):
        """Transformed curve using inputs up to and including order n."""
        return self.values[self.orders.index(n)]


def _curves(table):
    columns = table["columns"]
    diagnostics = tuple(zip(*(c["approximants"] for c in columns), strict=True))
    orders = tuple(row[0]["order"] for row in diagnostics)
    values = tuple(tuple(cell["value"] if cell["eligible"] else None for cell in row)
                   for row in diagnostics)
    if "times" in table:
        from ._nlce_states import _transformed_values
        return _transformed_values(table["method"], orders, table["times"], values, diagnostics)
    return _transformed_grid(table["method"], orders, table["temperatures"], table["betas"],
                             values, diagnostics)


class _record(Mapping):
    def __init__(self, data):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def to_dict(self):
        """Return an independent copy of the entire native record."""
        return deepcopy(self._data)

    def save(self, path):
        """Save the complete numerical request and output in native JSON."""
        Path(path).write_text(json.dumps(self._data, allow_nan=False, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        """Read a JSON file saved by this plan or result class."""
        data = json.loads(Path(path).read_text())
        if data.get("backend") != cls._backend:
            raise ValueError("unexpected NLCE result type")
        return cls(data)


class NLCEPlan(_record):
    """Geometry and resource estimates from planning or a saved calculation."""
    _backend = "nlce_plan"

    @property
    def unit_incidence(self):
        """Number of translated units containing each basis site."""
        return tuple(self["plan"]["unit_incidence"])

    @property
    def units(self):
        """Resolved interaction groups with basis indices and cell offsets."""
        return self["plan"]["units"]

    @property
    def orders(self):
        """Per-order statistics, including the order-zero baseline where applicable."""
        return self["plan"]["orders"]

    def __repr__(self):
        rows = ["order  translated  representatives  solves  max sites  max states  ED bound (MiB)"]
        for x in self.orders:
            rows.append(f"{x['order']:5} {x['translated']:11} {x['representatives']:16} "
                        f"{x['solves']:7} {x['largest_sites']:10} {x['largest_dimension']:11} "
                        f"{x['workspace_bound_bytes']/2**20:14.2f}")
        if self["plan"]["spatial_note"]:
            rows.append(self["plan"]["spatial_note"])
        return "\n".join(rows)


class NLCEResult(_record):
    """Thermal or ground-state curves through each order. The stored increments are per cell."""
    _backend = "nlce"

    def __init__(self, data):
        super().__init__(data)
        self.order = data["computed_order"]
        self.orders = tuple(row["order"] for row in data["plan"]["orders"])
        self.ground_state = data.get("ground_state", False)
        self.betas = (math.inf,) if self.ground_state else tuple(data["betas"])
        cfg = data["input"]
        self.temperatures = tuple(cfg["expansion"].get("temperatures", ())) or tuple(
            1/b if b else math.inf for b in self.betas)
        self.observable_names = tuple(q.get("name", q.get("kind", "components"))
                                      for q in cfg.get("observables", [cfg["observable"]]
                                                       if "observable" in cfg else []))
        # Missing grades must never shift the remaining Padé powers. Empty
        # orders with no new clusters still have an explicit increment row.
        exp = cfg["expansion"]
        self.charge_name, self.charge_shifts = None, ()
        if "charge_sweep" in exp or "charge_sweep" in data["plan"]:
            sweep = exp.get("charge_sweep", {})
            self.charge_name = sweep.get("source")
            shifts = sweep.get("shifts", ())
            if (self.ground_state or self.charge_name not in self.observable_names or
                    not shifts or any(not isinstance(x, Real) or isinstance(x, bool)
                                      or not math.isfinite(x) for x in shifts) or
                    data["plan"].get("charge_sweep") != dict(
                        source=self.charge_name, shifts=len(shifts),
                        betas_per_shift=len(self.betas), method="conserved_labels")):
                raise ValueError("inconsistent NLCE charge sweep")
            self.charge_shifts = tuple(x for x in shifts for _ in self.betas)
            self.betas *= len(shifts)
            self.temperatures *= len(shifts)
        self.times, self.time_pairs, self._time_names = (), (), ()
        if "time_correlations" in cfg:
            spec = cfg["time_correlations"]
            self.times = tuple(_time_grid(spec["times"]))
            self._time_names = tuple(q["name"] for q in spec["probes"])
            self.time_pairs = _time_pairs(self._time_names, spec["pairs"])
            if self.ground_state or len(self.betas) != 1 or len(set(self._time_names)) != len(self._time_names):
                raise ValueError("inconsistent NLCE time probes or temperatures")
        scheme = exp.get("scheme", {"kind": "sites"})
        baseline = (scheme["kind"] in ("bonds", "units") or
                    scheme["kind"] == "rectangles" and scheme.get("ordering") == "arithmetic")
        first = 0 if baseline else 1
        if (not self.orders or self.orders[-1] != self.order or
                any(n != k for k, n in enumerate(self.orders, first)) or
                not self.betas or len(self.betas) != len(self.temperatures) or
                self.ground_state != exp.get("ground_state", False) or
                (self.ground_state and data["betas"]) or
                len(data["increments"]) != len(self.orders)):
            raise ValueError("inconsistent NLCE grid")
        expected = {(self._time_names.index(a), self._time_names.index(b)) for a, b in self.time_pairs}
        for grade, rows in zip(data["plan"]["orders"], data["increments"]):
            found = set()
            for row in rows:
                timed = row["quantity"] == "time_correlation"
                if len(row["values"]) != len(self.times if timed else self.betas):
                    raise ValueError("inconsistent NLCE grid")
                if timed:
                    pair = (row["a"], row["b"])
                    if pair not in expected or pair in found or any(row["delta"]):
                        raise ValueError("inconsistent NLCE time correlation")
                    found.add(pair)
            if expected and grade["translated"] and found != expected:
                raise ValueError("missing NLCE time correlation")

    @property
    def plan(self):
        """Read the recorded plan without enumerating clusters or solving again."""
        data = {key: value for key, value in self.items()
                if key not in ("increments", "computed_order")}
        data["backend"] = NLCEPlan._backend
        return NLCEPlan(data)

    def _divisor(self, per):
        if per not in ("cell", "site"):
            raise ValueError("per must be site or cell")
        divisor = 1 if per == "cell" else self.get("sites_per_cell")
        if not divisor:
            raise ValueError("physical spin count unavailable, use per='cell'")
        return divisor

    def _grid(self, quantity, per, a=0, b=0, weight=None):
        if self.ground_state and quantity in ("heat_capacity", "entropy", "log_partition"):
            raise ValueError(f"{quantity} is unavailable in a ground-state calculation")
        divisor = self._divisor(per)
        increments = []
        for rows in self["increments"]:
            chosen = []
            for row in rows:
                if row["quantity"] != quantity:
                    continue
                if weight is None:
                    if row["a"] == a and row["b"] == b:
                        chosen.append([v[0] for v in row["values"]])
                else:
                    f = weight(row["a"], row["b"], row["delta"])
                    if f:
                        chosen.append([f*complex(*v) for v in row["values"]])
            increments.append(tuple(_sum(col)/divisor for col in zip(*chosen))
                              if chosen else (0.,)*len(self.betas))
        return _grid_values(self.orders, self.temperatures, self.betas, tuple(increments))

    @property
    def energy(self):
        """Energy per physical site. Use energy.at_order(n) for the sum through order n."""
        return self._grid("energy", "site")

    @property
    def energy_per_cell(self):
        """Energy per primitive cell, including all sites in the cell."""
        return self._grid("energy", "cell")

    def heat_capacity(self, *, per="site"):
        """Return the thermal heat capacity in units of k_B per site or cell."""
        return self._grid("heat_capacity", per)

    def entropy(self, *, per="site"):
        """Return the thermal entropy in units of k_B per site or cell."""
        return self._grid("entropy", per)

    def log_partition(self, *, per="site"):
        """Return the natural logarithm of the partition function per site or cell."""
        return self._grid("log_partition", per)

    def expectation(self, name, *, per="site"):
        """Return the mean of the named observable per site or cell."""
        return self._grid("mean", per, self.observable_names.index(name))

    def susceptibility(self, first, second=None, *, per="site"):
        """Return the requested static response. Omit second for the diagonal response."""
        second = first if second is None else second
        i, j = sorted(self.observable_names.index(x) for x in (first, second))
        pairs = self["input"].get("susceptibilities")
        if pairs is not None and not any({a, b} == {first, second} for a, b in pairs):
            raise ValueError("unrequested susceptibility")
        return self._grid("susceptibility", per, i, j)

    def time_correlation(self, first, second=None, *, per="site"):
        """Complex equilibrium <first†(t) second(0)> minus the product of means.

        Omitting second selects an autocorrelation. The columns are indexed by
        times in input order. Each row is normalized per site or per cell.
        """
        from ._nlce_states import _state_values
        second = first if second is None else second
        if (first, second) not in self.time_pairs:
            raise ValueError("unrequested ordered time correlation")
        a, b = self._time_names.index(first), self._time_names.index(second)
        divisor = self._divisor(per)
        increments = []
        for rows in self["increments"]:
            values = next((row["values"] for row in rows if row["quantity"] == "time_correlation"
                           and row["a"] == a and row["b"] == b), None)
            increments.append(tuple(complex(*v)/divisor for v in values)
                              if values is not None else (0j,)*len(self.times))
        return _state_values(self.orders, self.times, tuple(increments))

    @property
    def momenta(self):
        """Requested momenta. The complete real-space data support additional points."""
        return tuple(tuple(q) for q in self["input"].get("static_structure", {}).get("momenta", []))

    def _channels(self, first, second):
        channels = [c["name"] for c in self["components"]]
        for name in (first, second):
            if name not in channels:
                raise ValueError(f"unrequested covariance channel {name!r}")
        return channels

    def covariance(self, first, second, *, momentum=(0,), per="site"):
        """Ordered connected equal-time product with the first operator adjointed."""
        from .geometry import _vec
        q = _vec(momentum)
        channels = self._channels(first, second)
        pos = [c["position"] for c in self["components"]]

        def phase(a, b, shift):
            if channels[a] != first or channels[b] != second:
                return 0
            turns = math.remainder(math.fsum(q[i]*(shift[i]+pos[b][i]-pos[a][i])
                                             for i in range(3)), 1.)
            if (turns*4).is_integer():
                return (1, 1j, -1, -1j)[int(turns*4) % 4]
            return cmath.exp(2j*math.pi*turns)

        return self._grid("covariance", per, weight=phase)

    def variance(self, name, *, momentum=(0,), per="site"):
        """Real equal-time variance. Reject non-real diagonal increments."""
        grid = self.covariance(name, name, momentum=momentum, per=per)
        _check_real(x for row in grid.increments for x in row)
        return grid.real

    def correlation(self, first, second, delta, *, per="site"):
        """Compatibility spelling for connected_correlation. NLCE stores connected pairs."""
        return self.connected_correlation(first, second, delta, per=per)

    def connected_correlation(self, first, second, delta=(0,), *, per="site"):
        """Ordered connected pair at a cell displacement, by name or component index.

        The default displacement is the home cell. Names sum over matching
        components. Use per="cell" to retain the cell sum without dividing by
        the number of physical spins.
        """
        shift = _shift(delta, self["input"]["model"].get("dimension", 1))
        components = self["components"]

        def select(name):
            if isinstance(name, str):
                self._channels(name, name)
                return {i for i, x in enumerate(components) if x["name"] == name}
            i = _order(name, "component")
            if i >= len(components):
                raise ValueError("unknown component index")
            return {i}

        left, right = select(first), select(second)
        return self._grid("covariance", per, weight=lambda i, j, d: (
            i in left and j in right and tuple(d) == shift))
