"""Public calculations compile independently of solver execution."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json
from math import isfinite
from numbers import Real

from .hamiltonian import model
from ._classical import _classical_layout
from .model import _plain, _twice_spin, _order
from .operators import _layout, _ordered


class _Omitted:
    def __repr__(self):
        return "..."


_MISSING = _Omitted()


def _named(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("measurement names must be nonempty strings")
    return name


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


class _calculation:
    """A snapshot of one expansion. Add measurements, inspect describe() and call run()."""
    def __init__(self, m, kind, *, order, axes=None, algorithm=None, arithmetic=None,
                 symmetry=None, limits=None, backend=None, blocks=None, strong=None,
                 block_origins=None, wave_storage=None, reference_exchanges=None):
        if not isinstance(m, model) or not m._spaces:
            raise ValueError("expected a populated glc.model")
        self.kind = kind
        self.thermal = kind == "high_temperature"
        self.frequency = kind == "frequency_moments"
        self.exact = arithmetic == "rational"
        if arithmetic not in (None, "floating", "quad", "rational"):
            raise ValueError("unknown arithmetic")
        if algorithm == "virtual" and kind != "high_field":
            raise ValueError("virtual requires high_field")
        if algorithm == "inverse_response" and (kind != "local_product" or arithmetic not in (None, "floating")):
            raise ValueError("inverse_response requires floating local_product")
        if backend not in (None, "spin", "local"):
            raise ValueError("backend must be spin or local")
        m = m._snapshot()
        self.classical = next(iter(m._spaces.values()))["kind"] == "classical"
        if self.classical and (not self.thermal or backend is not None or blocks is not None):
            raise ValueError("classical spins require high_temperature with automatic backend")
        if self.classical:
            if algorithm == "ordinary":
                algorithm = "clusters"
            if algorithm not in (None, "auto", "clusters", "renormalized"):
                raise ValueError("classical algorithm must be auto, clusters or renormalized")
        elif algorithm not in (None, "clusters", "sites", "rectangles", "virtual", "inverse_response", "abstract_graphs"):
            raise ValueError("unknown expansion algorithm")
        ordinary = not m._products and all(s["kind"] == "spin" for s in m._spaces.values())
        local = not self.classical and (kind == "local_product" or not ordinary or backend == "local")
        if local and (kind in ("ising", "high_field") or backend == "spin"):
            raise ValueError("this expansion requires ordinary spin sites and exchanges")
        if algorithm == "abstract_graphs" and (
                self.classical or (self.thermal and (not ordinary or local or arithmetic == "quad"))
                or (not self.thermal and arithmetic not in (None, "floating"))):
            raise ValueError("abstract_graphs requires floating ground states or floating or rational thermal spins")
        if not self.classical and (self.thermal or local) and algorithm not in (
                None, "clusters", "inverse_response", "abstract_graphs"):
            raise ValueError("this expansion requires clusters")
        self._exact_graphs = self.thermal and self.exact and algorithm == "abstract_graphs"
        if self.exact and not self.classical:
            if local or kind == "high_field" or (not self._exact_graphs and any(
                    _twice_spin(s["spin"]) != 1 for s in m._spaces.values())):
                raise ValueError("rational expansions require ordinary spin-half Ising or thermal input")
            if self.thermal and algorithm not in (None, "abstract_graphs"):
                raise ValueError("omit algorithm for rational thermal calculations")
            if not self.thermal:
                if algorithm not in (None, "sites"):
                    raise ValueError("rational Ising requires sites")
                algorithm = "sites"
        self.layout = (_classical_layout(m) if self.classical else
                       _layout(m, local, blocks, strong, block_origins, reference_exchanges))
        self.exp = dict(kind=kind, order=_order(order))
        if axes is not None:
            self.exp["reference_axes"] = deepcopy(_ordered(axes, m._spaces))
        if algorithm is not None:
            self.exp["algorithm"] = algorithm
        if arithmetic is not None:
            self.exp["arithmetic"] = arithmetic
        self.options = {}
        if symmetry is not None:
            if not isinstance(symmetry, (Mapping, bool)):
                raise TypeError("symmetry must be Boolean or a mapping")
            self.options["symmetry"] = (dict(enabled=symmetry) if isinstance(symmetry, bool)
                                        else deepcopy(dict(symmetry)))
        limits = deepcopy(dict(limits or {}))
        if wave_storage is not None:
            if {"sparse_waves", "wave_storage"} & limits.keys():
                raise ValueError("set wave storage only once")
            limits["wave_storage"] = wave_storage
        if {"sparse_waves", "wave_storage"} & limits.keys():
            if not local or self.thermal or limits.get("wave_storage", "auto") not in (
                    "auto", "dense", "sparse") or {"sparse_waves", "wave_storage"} <= limits.keys():
                raise ValueError("expected one local-product wave storage policy")
        if limits:
            self.options["limits"] = limits
        self.obs = {}
        self._means = set()
        self._pairs = []
        self._spatial_pairs = []
        self.sectors = set()

    def _zero(self, *, exact=False):
        if self.frequency or self.thermal or (self.exact and not exact):
            raise ValueError("measurement not available in this expansion")

    def add_observable(self, name, op=_MISSING):
        """Attach an expectation and, at high temperature, its source response.

        Supply (name, op) or a nonempty mapping of names to operators. Floating thermal,
        rational thermal graph and frequency moment calculations support multiple sources. A mapping is
        added in iteration order after all entries have passed validation.
        """
        if op is _MISSING:
            if not isinstance(name, Mapping):
                raise TypeError("expected (name, op) or a mapping of names to operators, "
                                "such as glc.cartesian_moments()")
            if not name:
                raise ValueError("expected a nonempty observable mapping")
            entries = name.items()
        else:
            entries = ((name, op),)
        pending = {}
        for label, probe in entries:
            if _named(label) in self.obs or label in pending:
                raise ValueError(f"duplicate observable name {label!r}")
            if (self.obs or pending) and self.exp.get("field_order", 2) > 2:
                raise ValueError("field_order above two requires a single thermal observable")
            if (self.obs or pending) and (not (self.thermal or self.frequency) or
                                      (self.exact and not self._exact_graphs)):
                raise ValueError("this expansion supports only one observable")
            data = self.layout.probe(probe)
            if self.exact and not self.classical and "tensors" in data:
                raise ValueError("rational bond observables require one shared diagonal tensor")
            pending[label] = dict(deepcopy(data), name=label)
        self.obs.update(pending)

    def add_expectation(self, name, op=_MISSING):
        """Register a thermal mean without requesting its susceptibility.

        Accepts (name, op) or a mapping of names to operators. Use
        add_susceptibility(first, second) for individual response pairs.
        Sources registered by add_observable keep all their mutual responses.
        Requires field_order=2 and floating thermal or rational thermal graph input.
        With abstract_graphs, selected bilinear bond tensors are supported
        here as means only.
        """
        if not self.thermal or (self.exact and not self._exact_graphs) or self.exp.get("field_order", 2) != 2:
            raise ValueError("add_expectation requires floating high_temperature and field_order=2")
        before = set(self.obs)
        self.add_observable(name, op)
        self._means.update(self.obs.keys() - before)

    def add_susceptibility(self, first, second=None, *, spatial=False):
        """Add one static response between registered thermal sources.

        Omit second for the diagonal. Each unordered pair is needed once.
        By default at least one name must come from add_expectation.
        With spatial=True save the connected Kubo response by displacement
        for arbitrary later momenta. This also accepts pairs already implicit
        in add_observable. Requires floating or quad thermal clusters, or thermal abstract graphs.
        """
        second = first if second is None else second
        for key in (first, second):
            if _named(key) not in self.obs:
                raise ValueError(f"register thermal source {key!r} before its susceptibility")
        if not isinstance(spatial, bool):
            raise TypeError("spatial must be a boolean")
        if (first, second) in self._spatial_pairs or (second, first) in self._spatial_pairs:
            raise ValueError("duplicate susceptibility pair")
        if spatial:
            if (self.kind != "high_temperature" or (self.exact and not self._exact_graphs) or
                    (not self.classical and self.exp.get("algorithm", "clusters") not in ("clusters", "abstract_graphs")) or
                    self.exp.get("field_order", 2) != 2 or self.exp["order"] < 2):
                raise ValueError("spatial susceptibility requires floating high_temperature "
                                 "clusters, order >= 2 and field_order=2")
            self._spatial_pairs.append((first, second))
            return
        if first not in self._means and second not in self._means:
            raise ValueError("use add_expectation for selective thermal responses")
        if (first, second) in self._pairs or (second, first) in self._pairs:
            raise ValueError("duplicate susceptibility pair")
        self._pairs.append((first, second))

    def _sector(self, kind, momenta, evaluate_at, **options):
        self._zero(exact=kind == "one")
        algo = self.exp.get("algorithm", "clusters")
        if algo == "inverse_response":
            raise ValueError("use add_static_response(..., gap=True) for the selected pole")
        if algo == "rectangles" or (kind == "pair" and algo not in ("clusters", "abstract_graphs")):
            raise ValueError("excitation sector incompatible with algorithm")
        if kind in self.sectors or (self.sectors and "isolated" in self.sectors | {kind}):
            raise ValueError("repeated or incompatible excitation sector")
        levels = options.get("excitation_levels")
        if isinstance(levels, str):
            if levels == "lowest_multiplet" and not self.layout.local:
                raise ValueError("lowest_multiplet requires local_product")
            if levels not in ("lowest_multiplet", "all"):
                raise ValueError("expected a level list, all or lowest_multiplet")
        if kind != "isolated":
            options["excitations"] = True
        updates = dict(options, momenta=momenta, evaluate_at=evaluate_at)
        updates = {k: _plain(v) for k, v in updates.items() if v is not None}
        for k, v in updates.items():
            if k in self.exp and v != self.exp[k]:
                raise ValueError(f"inconsistent {k} across excitation sectors")
        self.exp.update(deepcopy(updates))
        self.sectors.add(kind)

    def add_excitations(self, *, levels=None, momenta=None, evaluate_at=None):
        """Request one-particle hopping for a zero-temperature expansion.

        Select retained levels where supported. A local product defaults to
        the lowest excited multiplet. Momenta in reciprocal lattice units
        and evaluate_at set the initial evaluation. The result supports
        band_branches() for formal series and spectrum() for evaluated energies.
        """
        if self.exact and levels is not None:
            raise ValueError("rational excitations use the single spin flip")
        self._sector("one", momenta, evaluate_at, excitation_levels=levels)

    def add_two_particle(self, *, levels=None, momenta=None, evaluate_at=None, particle_grading=None):
        """Request one-particle hopping and the full irreducible pair interaction.

        Use floating interaction clusters or algorithm="abstract_graphs".
        Pair spectral weights require interaction clusters. On the saved result, call
        pair_bound_series(momenta) for pole series or pair_spectrum(momenta,
        cutoff=...) for levels at a given coupling. To obtain weights, add
        named probes with add_dynamical_structure_factor() before running.
        pair_weight_series(momenta) then gives the integrated pair weights.

        Explicit particle_grading selects the sector to continue in a
        high-field spin model. See docs/python/sectors.md before assigning it.
        """
        if particle_grading is not None and self.kind != "high_field":
            raise ValueError("particle_grading requires high_field")
        self._sector("pair", momenta, evaluate_at, excitation_levels=levels,
                     two_particle=True, particle_grading=particle_grading)

    def add_isolated_pair(self, *, bare_energy, momenta, particle_grading=None):
        """Continue a separated pair family at the specified bare excitation energy.

        Supply a nonempty list of momenta in reciprocal lattice units. This
        spin calculation excludes other sector requests. Each point in
        result.isolated_pair_series() has poles and bound_states. With
        dynamical probes, pole.weight(name) gives one multiplet's series
        and point.total_weight(name) gives the whole family's series.
        Use add_two_particle() for the continuum or a new momentum path.
        """
        if self.layout.local or (particle_grading is not None and self.kind != "high_field"):
            raise ValueError("unsupported isolated pair reference")
        if momenta is None or not len(momenta):
            raise ValueError("isolated pairs require momenta")
        self._sector("isolated", momenta, None, isolated_pair=dict(bare_energy=bare_energy),
                     particle_grading=particle_grading)

    def _probes(self, section, probes, **options):
        if not (section in ("static_structure", "thermal_frequency_moments",
                            "thermal_cumulants", "quantum_fisher_information", "time_correlations") and self.thermal and
                (not self.exact or self._exact_graphs)):
            self._zero()
        if section in self.options or not isinstance(probes, Mapping) or not probes:
            raise ValueError("expected one nonempty mapping of named probes per measurement family, "
                             "such as glc.cartesian_moments()")
        values = [dict(self.layout.probe(op), name=_named(name)) for name, op in probes.items()]
        self.options[section] = deepcopy(dict(probes=values,
                                              **{k: v for k, v in options.items() if v is not None}))

    def add_dynamical_structure_factor(self, probes):
        """Save transition amplitudes for a mapping of probe names to operators.

        Selects one-particle excitations when no sector was requested. With
        add_two_particle() it includes pair amplitudes. Use the probes keyword
        on spectrum() to recombine channels. Requires floating zero temperature.
        """
        self._probes("dynamics", probes)

    def add_static_structure_factor(self, probes, *, momenta=None, pairs=None):
        """Ordered, connected equal-time tensors of named operators."""
        self._probes("static_structure", probes, momenta=momenta, pairs=pairs)

    def add_cumulants(self, probes, *, orders):
        """Request connected equal-time cumulants of each named onsite sum.

        For ordinary quantum spin high-temperature expansions. The order in
        the probe is independent of the order in beta. Each series is the
        indicated derivative at zero of log Tr[exp(t M) exp(-beta H)].
        Use result.cumulant(name, k) to read it. With abstract_graphs every
        source must be uniform and conserved. Allow for trace order N+k.
        """
        if not self.thermal or self.exact or self.classical or self.layout.local:
            raise ValueError("cumulants require ordinary floating thermal spins")
        if not isinstance(orders, Iterable) or isinstance(orders, (str, bytes, Mapping)):
            raise ValueError("provide a sequence of cumulant orders")
        ks = [_order(k, "cumulant order") for k in orders]
        if not ks or len(set(ks)) != len(ks) or min(ks) < 1 or max(ks) > 32:
            raise ValueError("expected distinct cumulant orders from 1 through 32")
        self._probes("thermal_cumulants", probes, orders=ks)

    def add_quantum_fisher_information(self, probes):
        """Save the SLD Fisher matrix of named unitary generators through beta^order.

        Read the density with qfi() at any momentum or use qfi_at() for a
        displacement. For pure ground states request the equal-time table.
        """
        if (self.kind != "high_temperature" or self.classical or
                (self.exact and not self._exact_graphs)):
            raise ValueError("QFI requires quantum high_temperature with floating, quad "
                             "or rational abstract graphs")
        self._probes("quantum_fisher_information", probes)

    def add_frequency_moments(self, probes, *, powers):
        """Expand selected raw frequency moments of named probes in beta.

        For floating quantum high_temperature calculations, including local
        systems, or rational thermal abstract_graphs. Each power k returns the ordered <A† ad_H^k B> series through
        the requested thermal order. Power zero is connected. Read with
        result.frequency_moment() or result.frequency_moment_at().
        """
        if not self.thermal or (self.exact and not self._exact_graphs) or self.classical:
            raise ValueError("thermal frequency moments require floating quantum high_temperature")
        if isinstance(powers, (str, bytes, Mapping)):
            raise ValueError("provide a sequence of frequency powers")
        ks = [_order(k, "frequency power") for k in powers]
        if not ks or len(set(ks)) != len(ks):
            raise ValueError("expected distinct nonnegative frequency powers")
        if max(ks) + self.exp["order"] > 32:
            raise ValueError("thermal order plus frequency power exceeds 32")
        self._probes("thermal_frequency_moments", probes, powers=ks)

    def add_covariances(self, *, momenta=None, pairs=None):
        """Compute equal-time covariances of all named thermal observables during run()."""
        if not self.thermal or (self.exact and not self._exact_graphs) or not self.obs:
            raise ValueError("add_covariances requires named floating thermal observables")
        if "static_structure" in self.options:
            raise ValueError("equal-time measurements already requested")
        self.options["static_structure"] = deepcopy(
            {k: v for k, v in dict(momenta=momenta, pairs=pairs).items() if v is not None})

    def add_static_response(self, op=None, *, kind="field", contact=None, wavevector=None,
                            a_power=0, b_power=0, gap=False, method="auto"):
        """Request a zero-temperature energy derivative for a field, twist or general source.

        Supply the linear insertion op, quadratic contact, or both. a_power
        and b_power multiply the respective terms by lambda to power 0 or 1.
        wavevector modulates the linear insertion. For kind='field' read
        result.static_response().susceptibility. For equal-time products
        use add_static_structure_factor(). For local_product with
        algorithm="inverse_response" or algorithm="abstract_graphs",
        gap=True also returns the excitation visible in this field channel
        as result.static_response().gap. With abstract_graphs and a linear
        source, method="auto" uses the inverse moment unless requesting a gap.
        Use method="direct" to force energy derivatives. See docs/python/response.md.
        """
        self._zero()
        if (kind not in ("field", "derivative", "twist") or "static_response" in self.options
                or (op is None and contact is None) or (wavevector is not None and op is None)):
            raise ValueError("invalid or repeated static response")
        pole = (self.exp["kind"] == "local_product" and
                self.exp.get("algorithm") in ("inverse_response", "abstract_graphs"))
        if not isinstance(gap, bool) or (gap and not pole):
            raise ValueError("gap=True requires algorithm='inverse_response' or local_product with abstract_graphs")
        data = dict(kind=kind)
        if method not in ("auto", "direct", "inverse_moment"):
            raise ValueError("static response method must be auto, direct or inverse_moment")
        if method != "auto":
            if gap or self.exp.get("algorithm") == "inverse_response":
                raise ValueError("inverse_response does not accept an explicit static response method")
            if method == "inverse_moment" and (op is None or self.exp.get("algorithm") != "abstract_graphs"):
                raise ValueError("inverse_moment requires abstract_graphs and a linear source")
            data["method"] = method
        if gap:
            data["gap"] = True
        for key, source, power in (("A", op, a_power), ("B", contact, b_power)):
            if power not in (0, 1) or (power and source is None):
                raise ValueError("invalid static source power")
            if source is not None:
                mode = wavevector if key == "A" else None
                if mode is not None and self.exp.get("algorithm") == "abstract_graphs" and any(
                        not (2*float(x)).is_integer() for x in mode):
                    if gap or any(any(offset) for _, _, offset in self.layout.location.values()):
                        raise ValueError("generic wavevectors need unshifted blocks and no gap")
                    mode = None
                data[key] = self.layout.probe(source, mode)
                if power:
                    data[key.lower()+"_power"] = power
        if wavevector is not None:
            data["wavevector"] = wavevector
        self.options["static_response"] = deepcopy(data)

    def request(self):
        """An independent Python mapping, suitable for glc.run or glc.native_input."""
        return self._request(coupled=False)

    def _request(self, *, coupled):
        exp = dict(self.exp)
        if exp.get("field_order", 2) > 2 and len(self.obs) != 1:
            raise ValueError("field_order above two requires a single thermal observable")
        if exp.get("algorithm") == "inverse_response" and (
                coupled or "static_response" not in self.options or self.obs or self.sectors):
            raise ValueError("inverse_response requires add_static_response alone")
        if "auxiliary_field" in exp and not coupled:
            if exp.setdefault("algorithm", "sites") != "sites":
                raise ValueError("auxiliary_field with clusters requires glc.experimental.coupled")
            limits = self.options.get("limits", {})
            if limits.get("site_level_bound") and (
                    self.sectors or (self.obs and not limits.get("require_site_certificate"))):
                raise ValueError("auxiliary_field with site_level_bound needs energy alone "
                                 "or a certified diagonal observable")
            if (self.sectors - {"one"} or "excitation_levels" in exp or
                    {"static_structure", "static_response", "dynamics"} & self.options.keys()):
                raise ValueError("auxiliary_field supports energy, one observable "
                                 "and ordinary one-particle excitations")
        if "dynamics" in self.options and not self.sectors:
            if exp.get("algorithm") == "rectangles":
                raise ValueError("rectangles do not support dynamical probes")
            exp["excitations"] = True
        data = dict(model=self.layout.data, expansion=exp, **self.options)
        if self.frequency:
            if not self.obs:
                raise ValueError("frequency moments require at least one named probe")
            data["frequency_moments"] = dict(probes=list(self.obs.values()))
            return _plain(data)
        static = self.options.get("static_structure")
        if static is not None and "probes" not in static:
            data["static_structure"] = dict(static, probes=list(self.obs.values()))
        if self.obs:
            if self._means or self._spatial_pairs:
                full = [name for name in self.obs if name not in self._means]
                data["susceptibilities"] = [(a, b) for i, a in enumerate(full) for b in full[i:]]
                data["susceptibilities"].extend(self._pairs)
                if self._spatial_pairs:
                    spatial = {frozenset(pair) for pair in self._spatial_pairs}
                    data["susceptibilities"] = [pair for pair in data["susceptibilities"]
                                                if frozenset(pair) not in spatial]
                    data["spatial_susceptibilities"] = list(self._spatial_pairs)
            if self.thermal and (self._means or self._spatial_pairs or
                                 self.layout.local or len(self.obs) > 1):
                data["observables"] = list(self.obs.values())
            else:
                data["observable"] = next(iter(self.obs.values()))
        return _plain(data)

    def site_map(self):
        """Describe physical to compiled site, image and exchange assignments."""
        import glc
        data = self.layout.site_map()
        data["model_sha256"] = _digest(glc.native_input(self.request())["model"])
        return data

    def describe(self):
        """Return the reference split, assignments and requested sectors without solving."""
        cfg = self.request()
        backend = "classical" if self.classical else "local" if self.layout.local else "spin"
        variable = "frequency power" if self.frequency else "beta" if self.thermal else "lambda"
        lines = [f"{self.kind}   {backend}   order {self.exp['order']}   {variable}"]
        if self.classical:
            import glc
            native = glc.native_input(cfg)
            info = (glc._quad.call("classical-info", native) if glc._quad.requested(native)
                    else json.loads(glc._native.classical_info_json(glc._dumps(native))))
            lines.append(f"kernel {info['kernel']}   measure {info['measure']}")
        if self.kind == "local_product":
            lines.extend(["h0 = onsite terms and internal_bonds",
                          "v = weak_bonds, weak onsite terms, external bonds and products"])
        if "reference_fields" in self.exp:
            lines.extend(["h0 = -sum_i reference_fields[i] . S_i (energy units)",
                          "v = physical Hamiltonian - h0"])
        if "auxiliary_field" in self.exp:
            lines.extend([f"auxiliary_field = {self.exp['auxiliary_field']} (energy units)",
                          "A = sum_i auxiliary_field[i] reference_axes[i] . S_i",
                          "h0 = diagonal - A, v = off-diagonal + A"])
        if "field_order" in self.exp:
            lines.append(f"field derivatives of log Z through order {self.exp['field_order']}")
        lines.extend(self.layout.describe())
        lines.append("observables: " + ", ".join(self.obs))
        if self._means:
            pairs = ", ".join(f"({a}, {b})" for a, b in cfg["susceptibilities"])
            lines.append("susceptibilities: " + (pairs or "none"))
        sectors = set(self.sectors)
        if "pair" in sectors or (not sectors and "dynamics" in cfg):
            sectors.add("one")
        lines.append("sectors: " + ", ".join(sorted(sectors)))
        if self.layout.local and "one" in sectors:
            lines.append("levels: " + str(self.exp.get("excitation_levels", "lowest_multiplet")))
        for channel in ("dynamics", "static_structure", "thermal_frequency_moments", "thermal_cumulants",
                        "quantum_fisher_information"):
            if channel in cfg:
                lines.append(channel + ": " + ", ".join(p["name"] for p in cfg[channel]["probes"]))
        rows = self.layout.sites
        known = all(s.get("kind") != "local" or "physical_spins" in s for s in rows)
        lines.append("normalization: per cell" + (" and per physical spin" if known else ""))
        lines.append("requests: " + ", ".join(k for k in cfg if k not in ("model", "expansion")))
        return "\n".join(lines)

    def run(self, *, threads=None, progress=None):
        """Compute the expansion and return the corresponding result object.

        Ordinary series give Result or ExactResult. Equilibrium NLCE gives
        NLCEResult. Quenches and diagonal ensembles have separate result types.

        threads sets the requested worker count. progress(size, count)
        receives enumeration updates. Grouped calculations retain their
        original site map. Call result.save(path) to keep it on disk.
        """
        import glc
        result = glc.run(self.request(), threads=threads, progress=progress)
        if isinstance(result, glc.Result):
            result._physical_handles = tuple(self.layout.m._spaces)
            if self.layout.grouped:
                result._site_map = self.site_map()
        return result


def frequency_moments(m, *, order, backend=None, blocks=None, block_origins=None, limits=None,
                      arithmetic=None):
    """Infinite-temperature spectral moments through the frequency power order.

    Attach named probes with add_observable and call run(). Each order k is
    a raw moment with [H, ...] applied k times. No expansion in beta or
    excitation-sector selection is needed. Both onsite parts, internal
    exchanges and translated products enter the physical Hamiltonian.
    """
    if blocks is not None:
        if backend not in (None, "local"):
            raise ValueError("grouping sites requires the local backend")
        backend = "local"
    if arithmetic == "rational":
        raise ValueError("frequency moments require floating or quad arithmetic")
    return _calculation(m, "frequency_moments", order=order, backend=backend, arithmetic=arithmetic,
                        blocks=blocks, block_origins=block_origins, limits=limits)


def high_temperature(m, *, order, field_order=2, algorithm=None, arithmetic=None, symmetry=None,
                     limits=None, backend=None):
    """Return a calculation for the thermal trace through beta**order.

    Use add_observable() for source derivatives through order-1 and
    add_covariances() for ordered equal-time products through order.
    Use add_expectation() with optional add_susceptibility() to select
    responses. Use add_cumulants() for connected equal-time moments
    of onsite sums and add_frequency_moments() to expand quantum spectral
    moments through the full thermal order.
    For one observable Q, field_order=k also gives derivatives of log Z
    through degree k in H-sQ at s=0, with the physical field held fixed.
    Read these with result.field_derivative(name, k).
    For classical spins, omit algorithm or use "auto" to select the
    vertex-renormalized solver for uniform measurements and clusters for
    spatial probes or cluster-specific limits. Force either algorithm with
    "renormalized" or "clusters" ("ordinary" also selects clusters).
    describe() and result["classical"]["kernel"] show the kernel used.
    Call run() to compute the series. Matrix sites and blocks select the
    local backend. Classical descriptors use the unit-spin
    thermal backend with floating equal-time data. The default quantum rational
    solver requires supported spin-half inputs.
    With floating quantum spins, omitting algorithm lets GLC select
    integer graphs for extended networks with repeated exchange tensors.
    Inspect result["algorithm"] or use algorithm="clusters" to force
    interaction clusters. Setting algorithm="abstract_graphs" normally uses integer
    traces for compatible equal-spin XYZ models. Floating selection
    checks the probes, field derivatives and orders before choosing a
    kernel. A general onsite matrix or a bond susceptibility can select
    matrix or product traces on the same model. For floating positive
    frequency moments on extended lattices with spin >= 3/2, auto can
    select local products based on order, power, exchange and probe count.
    Check result["kernel"]. Other floating spin Hamiltonians use induced
    site graphs, including fields, mixed spins and directed exchange.
    Set limits={"thermal_graph_kernel": "products"} for local
    traces of thermodynamics, field responses, spatial correlations and
    frequency moments (order + power <= 12). Outside the integer class,
    auto prefers products with any spin >= 1 within these limits, except
    for bond probes, quantum Fisher information and equal-time cumulants.
    Small coupled systems with at most 1024 states per finite component
    favour matrix traces subject to the basis and workspace limits.
    "integer" and "general" force integer and finite matrix traces.
    See docs/python/abstract-graphs.md for limits.
    See docs/python/response.md for susceptibility versus covariance.
    """
    calc = _calculation(m, "high_temperature", order=order, algorithm=algorithm,
                        arithmetic=arithmetic, symmetry=symmetry, limits=limits, backend=backend)
    degree = _order(field_order, "field_order")
    if degree != 2:
        if degree < 2 or degree > calc.exp["order"]:
            raise ValueError("require 2 <= field_order <= order")
        calc.exp["field_order"] = degree
    return calc


def high_field(m, *, order, reference_fields=None, algorithm=None, arithmetic=None,
               symmetry=None, limits=None):
    """Expand from physical onsite terms or independent effective spin fields.

    Pass one nonzero three-vector per site in cell order, or a mapping
    keyed by the original site handles. Each vector h has energy units
    and contributes -h.S to H0 directly, without g or mu_b. The solver uses
    H(lambda) = (1-lambda) H0 + lambda Hphysical. Equal field magnitudes
    separate different total spin-deviation numbers at lambda=0.
    Use algorithm="abstract_graphs" for floating induced graphs with
    bond measurements, one-particle weights or the full pair interaction.
    See docs/python/abstract-graphs.md.
    Energy-only requests with reference_fields default to induced sites.
    Ordinary first-level hopping can select compact graphs automatically
    on branching networks or long paths. Inspect result["algorithm"].
    Set algorithm="clusters" to require interaction clusters. For an exact product
    vacuum, algorithm="virtual" with add_excitations() computes the hopping
    series using virtual configurations modulo translations. It requires a
    certified vacuum and separated one-particle reference energies.
    Omit reference_fields to keep the full physical onsite terms in H0.
    """
    calc = _calculation(m, "high_field", order=order, algorithm=algorithm, arithmetic=arithmetic,
                        symmetry=symmetry, limits=limits)
    if reference_fields is not None:
        if algorithm not in (None, "clusters", "sites", "virtual", "abstract_graphs"):
            raise ValueError("reference_fields requires clusters, virtual or energy-only sites")
        fields = []
        for row in _ordered(reference_fields, m._spaces):
            v = _plain(row)
            error = "reference_fields needs a finite nonzero three-vector per site"
            if (not isinstance(v, list) or len(v) != 3 or
                    any(isinstance(x, bool) or not isinstance(x, (Real, Decimal)) for x in v)):
                raise ValueError(error)
            try:
                field = [float(x) for x in v]
            except (ValueError, OverflowError) as exc:
                raise ValueError(error) from exc
            if not any(field) or not all(map(isfinite, field)):
                raise ValueError(error)
            fields.append(v if arithmetic == "quad" else field)
        calc.exp["reference_fields"] = fields
    return calc


def ising(m, *, axes, order, auxiliary_field=None, algorithm=None, arithmetic=None,
          symmetry=None, limits=None, reference_branch=None):
    """Expand about the specified local spin directions.

    A pattern with lower reference energy in the same cell invalidates the
    supplied axes. Large cells are screened by reversal and local relaxation.
    Use reference_branch="formal" only to continue a specified Ising branch
    for floating energy or expectations. This skips the cell stability screen
    and the results may belong to a metastable phase.
    Select algorithm="abstract_graphs" to reuse induced graphs in floating
    calculations without auxiliary fields. Floating Ising energy and ordinary
    hopping on branching periodic networks with repeated interactions can
    select abstract graphs automatically at orders 6 through 22. See
    docs/python/abstract-graphs.md.
    Floating and quad calculations prefer induced sites for energy,
    expectations and ordinary level-one hopping. The separate static pass
    checks the source and its modulation independently. Read result["algorithm"]
    and result["static_calculation"]["algorithm"] when both are present.
    Force either "sites" or "clusters" for both passes with algorithm=.
    With induced sites, energy and one diagonal
    expectation can share the finite-order level bound. Check the result's
    site_level_bound entry or require it with site_level_bound=True and
    require_site_certificate=True in limits. Use limits={"site_level_bound":
    False} to keep all physical levels. Setting compact_states=False also
    disables the reachable-state reduction.

    auxiliary_field is a real energy, a sequence in basis order, or a site
    mapping. With A = sum_i t_i axes[i].S_i, H0 = Hdiag - A and V = Hoffdiag + A.
    glc.experimental.coupled uses floating interaction clusters with this
    split. For ordinary runs a nonzero shift selects sites for energy and
    one expectation or one-particle excitations. Off-diagonal onsite and bond
    expectations use the full site basis. Zero preserves the ordinary defaults.
    """
    if axes is None:
        raise ValueError("Ising requires a reference axis for each spin")
    calc = _calculation(m, "ising", order=order, axes=axes, algorithm=algorithm,
                        arithmetic=arithmetic, symmetry=symmetry, limits=limits)
    if reference_branch is not None:
        if reference_branch != "formal":
            raise ValueError('reference_branch must be "formal" or None')
        calc.exp["reference_branch"] = reference_branch
    if auxiliary_field is None:
        return calc
    scalar = isinstance(auxiliary_field, (Real, Decimal))
    error = "auxiliary_field needs a finite real energy or one per basis site"
    try:
        values = [auxiliary_field] if scalar else _ordered(auxiliary_field, m._spaces)
        if any(isinstance(x, bool) or not isinstance(x, (Real, Decimal)) for x in values):
            raise ValueError(error)
        strengths = [float(x) for x in values]
        if not all(map(isfinite, strengths)):
            raise ValueError(error)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(error) from exc
    if any(strengths):
        if calc.exact or algorithm not in (None, "sites", "clusters"):
            raise ValueError("auxiliary_field requires floating Ising sites or coupled clusters")
        if arithmetic == "quad":
            strengths = values
        calc.exp["auxiliary_field"] = strengths[0] if scalar else strengths
    return calc


def local_product(m, *, order, blocks=None, strong=None, block_origins=None,
                  symmetry=None, limits=None, wave_storage=None, algorithm=None,
                  reference_exchanges=None, internal_symmetry=None, arithmetic=None):
    """Return a calculation about the product of unique local ground states.

    Use finite matrix sites, placed templates or a complete periodic
    partition of physical spins in blocks. Internal exchanges enter H0
    unless strong selects a subset. For a selected exchange handle t
    with physical tensor J, reference_exchanges={t: J0} puts J0 in H0
    and J-J0 in V. Use a scalar for isotropic J0 or a real 3 by 3
    matrix in the orientation of t. The physical exchange is unchanged.
    All interblock exchanges enter lambda V.
    internal_symmetry defaults to "auto". For overlapping excitation
    energies, try verified commuting charges and then total spin on
    isotropic singlet blocks. Use "off" to disable these tests or "su2"
    to require spin symmetry and skip charge discovery. Explicit
    generators replace discovery. Add method="intertwiner" or
    method="characters" to their mapping for joint unitary actions.
    See docs/python/sectors.md.
    Call add_excitations() to retain local levels and run() to solve.
    Use algorithm="abstract_graphs" to group induced block supports in
    floating calculations. See docs/python/abstract-graphs.md.
    For a single block per cell with a closed field channel, the optional
    algorithm="inverse_response" takes add_static_response alone. Use
    gap=True on the measurement to follow its isolated pole. Unsupported
    models raise ValueError. See docs/python/response.md.
    See docs/python/references.md for translated blocks and level choices.
    """
    calc = _calculation(m, "local_product", order=order, blocks=blocks, arithmetic=arithmetic,
                        strong=strong, block_origins=block_origins, symmetry=symmetry,
                        limits=limits, wave_storage=wave_storage, algorithm=algorithm,
                        reference_exchanges=reference_exchanges)
    if internal_symmetry is not None:
        spec = deepcopy(internal_symmetry)
        if isinstance(spec, Mapping):
            if (set(spec) - {"generators", "method"} or
                    not isinstance(spec.get("generators"), (list, tuple))):
                raise ValueError("internal_symmetry expects a list of generators")
            for generator in spec["generators"]:
                if not isinstance(generator, Mapping) or not isinstance(
                        generator.get("local"), (list, tuple)):
                    raise ValueError("each internal generator needs a local list")
                for entry in generator["local"]:
                    if isinstance(entry, dict) and "unitary" in entry:
                        if "U" in entry:
                            raise ValueError("specify one local action")
                        entry["U"] = entry.pop("unitary")
        elif not isinstance(spec, str) or spec not in ("off", "auto", "su2"):
            raise ValueError("internal_symmetry expects auto, off, su2 or explicit generators")
        calc.exp["internal_symmetry"] = _plain(spec)
    return calc
