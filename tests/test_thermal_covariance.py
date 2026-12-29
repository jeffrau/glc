"""Ordered thermal traces, independent finite rings and public result access."""
from copy import deepcopy
from itertools import product
from math import log

import pytest
import glc

X, Y, Z = ([1, 0, 0], [0, 1, 0], [0, 0, 1])
AXES = dict(x=glc.spin(X), y=glc.spin(Y), z=glc.spin(Z))
J = [[.4, .1, .07], [-.16, -.23, .12], [.06, -.08, .55]]
B = [[0., .7, .07], [-.2, .13, .12], [.06, -.08, .35]]
FIELD = [.16, -.18, .33]


def one_spin():
    cell = glc.unit_cell([1])
    cell.add_site([0])
    return glc.model(cell, spin=.5, field=[0, 0, 2])


@pytest.mark.parametrize("backend", ["spin", "local"])
def test_ordered_commutator_lazy_and_saved(backend, tmp_path, monkeypatch):
    calc = glc.high_temperature(one_spin(), order=6, backend=backend)
    for name, op in AXES.items():
        calc.add_observable(name, op)
    r = calc.run()
    assert "static_structure" not in r
    path = tmp_path / "thermal.json"
    r.save(path)
    with pytest.raises(ValueError, match="saved"):
        glc.Result.load(path).variance("x")
    with pytest.raises(KeyError):
        r.covariance("x", "typo")
    assert "static_structure" not in r
    xy = r.covariance("x", "y")
    assert xy.order == 6 and xy.variable == "beta"
    # For H=-2 Sz, <Sx Sy> = i tanh(beta)/4. The two signs must survive.
    assert xy.coefficients == pytest.approx([0, .25j, 0, -1j/12, 0, 1j/30, 0])
    assert xy.truncate(3)(.1) == pytest.approx(1j*(.025-.001/12))
    assert xy.real.coefficients == (0.,)*7
    assert xy.imag.coefficients[1] == .25
    assert r.variance("z").coefficients == pytest.approx([.25, 0, -.25, 0, 1/6, 0, -17/180])
    assert r.variance("x").coefficients == pytest.approx([.25]+[0]*6)
    assert r.susceptibility("x").coefficients[3] == pytest.approx(-1/12)
    assert r.susceptibility("z").coefficients[1:] == pytest.approx(r.variance("z").coefficients[:5])
    calc.add_covariances(pairs=[dict(a=0, b=1, delta=[0])])
    eager = calc.run()
    assert eager.correlation(0, 1) == xy.coefficients
    assert eager.correlation(2, 2) == pytest.approx([.25]+[0]*6)
    # No extra solver work on cached or archived results, even for a new q.
    monkeypatch.setattr(glc._native, "thermal_covariance_json", lambda *a: pytest.fail("rerun"))
    r.save(path)
    for result in (r, eager, glc.Result.load(path)):
        assert result.covariance("y", "x", momentum=[.125]).coefficients == pytest.approx(
            [v.conjugate() for v in xy.coefficients])
        assert result.variance("z").coefficients == r.variance("z").coefficients
        assert result.series("static_structure_q0_probe2").variable == "beta"


def test_uniform_single_observable_and_zero_probe():
    calc = glc.high_temperature(one_spin(), order=3)
    calc.add_observable("z", glc.spin(Z))
    assert calc.run().variance("z").coefficients == pytest.approx([.25, 0, -.25, 0])
    calc.add_static_structure_factor({"zero": glc.spin([0, 0, 0])}, momenta=[])
    r = calc.run()
    assert r.variance("zero").coefficients == (0.,)*4
    with pytest.raises(KeyError):
        r.variance("z")


def test_ring_trace_all_powers():
    # At order three a connected cluster with two bond probes has at most
    # five edges, so a six-site periodic ring has no winding contributions.
    np = pytest.importorskip("numpy")
    length, order = 6, 3
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    link = cell.bond(a, a, [1])
    m = glc.model(cell, spin=.5, field=FIELD)
    m.add_exchange(link, J)
    probes = dict(x=glc.spin(X), y=glc.spin(Y), B=glc.bond_operator([link], B))
    calc = glc.high_temperature(m, order=order)
    calc.add_static_structure_factor(probes, momenta=[[0], [1/3]])
    r = calc.run(threads=2 if glc.has_openmp else 1)

    spin = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])/2
    def embed(site, op):
        return np.kron(np.eye(2**(length-1-site)), np.kron(op, np.eye(2**site)))
    ops = [[embed(i, s) for s in spin] for i in range(length)]
    def bond(i, t):
        return sum(t[j][k]*ops[i][j] @ ops[(i+1) % length][k] for j, k in product(range(3), repeat=2))
    h = sum(bond(i, J) - sum(f*s for f, s in zip(FIELD, ops[i])) for i in range(length))
    powers = [np.eye(len(h))]
    for n in range(1, order+1):
        powers.append(-h @ powers[-1] / n)
    z = np.array([np.trace(p) for p in powers])

    def mean(a):
        row = np.array([np.trace(a @ p) for p in powers])
        for n in range(order+1):
            row[n] = (row[n] - sum(z[k]*row[n-k] for k in range(1, n+1))) / z[0]
        return row

    for q in (0, 1/3, -1/3):
        phase = np.exp(2j*np.pi*q)
        # Probe centers are the actual lattice site and the oriented bond midpoint.
        fourier = [sum(phase**i*s[j] for i, s in enumerate(ops)) for j in (0, 1)]
        fourier.append(sum(phase**i * np.exp(1j*np.pi*q) * bond(i, B) for i in range(length)))
        for (x, a), (y, b) in product(zip(probes, fourier), repeat=2):
            expected = (mean(a.conj().T @ b) -
                        np.convolve(mean(a).conj(), mean(b))[:order+1]) / length
            assert r.covariance(x, y, momentum=[q]).coefficients == pytest.approx(expected, abs=1e-12)


def test_bulk_sum_vs_one_cell_and_graph_reuse():
    # For the commuting Ising chain <Sz0 SzR> = (-tanh(beta/4))^R / 4.
    cell = glc.unit_cell([1, 0], [0, 1])
    a = cell.add_site([0, 0])
    m = glc.model(cell, spin=.5)
    m.add_exchange(a, a, [1, 0], [[0]*3, [0]*3, Z])
    calc = glc.high_temperature(m, order=5)
    calc.add_static_structure_factor({"z": glc.spin(Z)})
    r = calc.run()
    assert r.variance("z").coefficients == pytest.approx([.25, -1/8, 1/32, -1/192, 1/1536, -1/15360])
    assert r.physical_correlation("z", a, a, [5, 0])[-1] == pytest.approx(-1/4096)
    assert r.physical_correlation("z", a, a, [0, 0]) == pytest.approx([.25]+[0]*5)
    # Add a second axis to force graph reuse across embeddings with different phases.
    m.add_exchange(a, a, [0, 1], [[0]*3, [0]*3, Z])
    calc = glc.high_temperature(m, order=4, limits=dict(worker_batch_size=1))
    calc.add_static_structure_factor(AXES, momenta=[[.2, -.125]])
    fast = calc.run()
    assert fast["static_calculation"]["graph_hits"] > 0
    cfg = calc.request()
    cfg["limits"] = dict(thermal_graphs=False, selection_rules=False, sector_blocks=False,
                         thermal_path_weights=False, thermal_defer_sources=False)
    full = glc.run(cfg, threads=3 if glc.has_openmp else 1)
    for x, y in product(AXES, repeat=2):
        for q in ([0], [.2, -.125], [.25, -.3]):
            assert fast.covariance(x, y, momentum=q).coefficients == pytest.approx(
                full.covariance(x, y, momentum=q).coefficients, abs=1e-13)


def test_spin_one_nonlinear_and_grouped_cell():
    cell = glc.unit_cell([1])
    a, b = cell.add_site([0]), cell.add_site([.4])
    m = glc.model(cell, spin={a: 1, b: .5}, field=FIELD)
    link = cell.bond(a, b, [0])
    m.add_exchange(link, J)
    q = glc.onsite([[[1, 0, 0], [0, 0, 0], [0, 0, 1]], [[0, 0], [0, 0]]])
    probes = dict(rank2=q, z=glc.spin(Z), M=glc.moment(X), B=glc.bond_operator([link], B))
    calc = glc.high_temperature(m, order=5)
    for name, op in probes.items():
        calc.add_observable(name, op)
    ordinary = calc.run()
    grouped = glc.Block()
    s = grouped.add_spin(1)
    u = grouped.add_spin(.5, position=[.4])
    grouped.add_exchange(s, u, J=J)
    block_model = glc.Model(field=FIELD)
    block_model.add_site(grouped)
    qs = [dict(name="rank2", kind="components", components=[
        dict(a=0, constituent=0, matrix=[[1,0,0],[0,0,0],[0,0,1]])]),
        dict(name="z", kind="spin", direction=Z), dict(name="M", kind="moment", direction=X),
        dict(name="B", kind="components", components=[
            dict(a=0, b=0, delta=[0], left="S0."+"xyz"[i], right="S1."+"xyz"[j],
                 coefficient=B[i][j]) for i, j in product(range(3), repeat=2)])]
    cfg = block_model.request(kind="high_temperature", order=5,
                              static_structure=dict(probes=qs, momenta=[[.33]]))
    local = glc.run(cfg)
    assert ordinary.variance("rank2").coefficients[0] == pytest.approx(1/9)
    for x, y in product(probes, repeat=2):
        for momentum in ([0], [.33]):
            v = ordinary.covariance(x, y, per="cell", momentum=momentum)
            assert v.coefficients == pytest.approx(local.covariance(
                x, y, per="cell", momentum=momentum).coefficients, abs=2e-13)
            assert v.coefficients == pytest.approx([2*t for t in ordinary.covariance(
                x, y, momentum=momentum).coefficients])


def test_general_local_products_and_disconnected_terms():
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    m = glc.model(cell, sites={a: glc.local_space([[0,0],[0,1]], {
        "X": [[0,1],[1,0]], "Y": [[0,-1j],[1j,0]], "I": [[1,0],[0,1]]})})
    link = cell.bond(a, a, [1])
    xy = glc.product(link, "X", "Y")
    reverse = glc.product(link.reversed(), "Y", "X")
    calc = glc.high_temperature(m, order=5)
    for name, op in dict(xy=xy, rev=reverse, I=glc.operator(a, "I"),
                         both=glc.components([xy, reverse])).items():
        calc.add_observable(name, op)
    r = calc.run()
    with pytest.raises(ValueError, match="physical spin"):
        r.variance("xy")
    assert r.variance("both", per="cell").coefficients == pytest.approx([4]+[0]*5)
    assert r.covariance("I", "both", per="cell").coefficients == pytest.approx([0]*6)
    assert r.covariance("xy", "rev", momentum=[.3], per="cell").coefficients == pytest.approx([1]+[0]*5)
    assert r.correlation(2, 2, [99]) == pytest.approx([1]+[0]*5)


def test_budget_validation_and_exact_rejection():
    m = one_spin()
    calc = glc.high_temperature(m, order=4)
    with pytest.raises(ValueError):
        calc.add_covariances()
    calc.add_static_structure_factor(AXES)
    with pytest.raises(ValueError):
        calc.add_covariances()
    cfg = calc.request()
    for key, limit in (("max_local_workspace_bytes", 100), ("max_support_workspace_bytes", 1),
                       ("max_states", 1), ("max_clusters", 1)):
        with pytest.raises((RuntimeError, ValueError), match=key):
            glc.run(dict(cfg, limits={key: limit}))
    exact = glc.high_temperature(m, order=3, arithmetic="rational")
    exact.add_observable("x", AXES["x"])
    with pytest.raises(ValueError):
        exact.add_covariances()
    with pytest.raises(ValueError):
        exact.add_static_structure_factor(AXES)
    duplicate = deepcopy(cfg)
    duplicate["static_structure"]["probes"][1]["name"] = "x"
    with pytest.raises(ValueError, match="unique"):
        glc.run(duplicate)
    with pytest.raises(ValueError):
        glc.run(dict(cfg, static_response=dict(A={"kind": "spin"})))


@pytest.mark.parametrize("lattice", ["square", "honeycomb"])
@pytest.mark.parametrize("arithmetic", ["floating", "quad"])
def test_endpoint_cancellation_scales_with_energy(lattice, arithmetic):
    if arithmetic == "quad" and not glc.has_quad:
        pytest.skip("requires quad")

    def solve(unit, **options):
        m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[.2*unit, 0, .4*unit])
        a = m.add_spin(.5)
        b = a
        if lattice == "honeycomb":
            b = m.add_spin(.5, [.25, .25])
            m.add_exchange(a, b, [0, 0], unit)
        for d in ([1, 0], [0, 1]):
            m.add_exchange(a, b, d, unit)
        c = glc.high_temperature(m, order=5, arithmetic=arithmetic, **options)
        c.add_static_structure_factor({"y": glc.spin("y")})
        r = c.run(threads=1)
        return [complex(v)/unit**i for i, v in enumerate(
            r.covariance("y", "y", momentum=[.17, .19]).coefficients)]

    # The reference has no endpoint pruning. Keep the guard on for both unit changes.
    ref = solve(1, limits={"thermal_order_bound_zeros": False})
    for unit in (1e-3, 1e3):
        assert solve(unit) == pytest.approx(ref, rel=3e-11, abs=2e-13)
    if arithmetic == "floating":
        assert solve(1e3, algorithm="abstract_graphs") == pytest.approx(ref, rel=3e-11, abs=2e-13)


@pytest.mark.parametrize("options", [{}, {"algorithm": "abstract_graphs"}])
@pytest.mark.parametrize("power", [0, 1, 2])
def test_diagonal_trace_scale_preserves_complex_cross_terms(options, power):
    def solve(u):
        m = glc.model(field=[.2*u, 0, .4*u])
        a, b = m.add_spin(1), m.add_spin(.5, [.5])
        m.add_exchange(a, b, [0], u)
        c = glc.high_temperature(m, order=4, **options)
        probes = {"a": glc.spin([.3, .6, -.2]), "y": glc.spin("y")}
        if power:
            c.add_frequency_moments(probes, powers=[power])
        else:
            c.add_static_structure_factor(probes)
        r = c.run(threads=1)
        for x, y in product(probes, repeat=2):
            q = [.23]
            row = (r.frequency_moment(x, power, y, momentum=q) if power else
                   r.covariance(x, y, momentum=q))
            yield [z/u**(i+power) for i, z in enumerate(row.coefficients)]

    reference = list(solve(1.))
    assert any(abs(v.imag) > 1e-5 for v in reference[1])
    for actual, expected in zip(solve(1000.), reference):
        assert actual == pytest.approx(expected, rel=3e-11, abs=2e-13)


@pytest.mark.parametrize("seed", [1, 4])
def test_scaled_half_power_and_sparse_mean(seed):
    # In the anisotropic case a half-power contraction cancels. For real
    # exchange the y probe can sample only vanishing entries of H^n.
    np = pytest.importorskip("numpy")

    def solve(unit, **options):
        rng = np.random.default_rng(seed)
        field = rng.uniform(-.5, .5, 3)
        if seed == 4:
            field[1] = 0
        m = glc.model(field=(field * unit).tolist())
        sites = [m.add_spin(1.5)]
        for i in (1, 2):
            sites.append(m.add_spin(float(rng.choice([.5, 1, 1.5])), [i/4]))
        for a, b in zip(sites, sites[1:]):
            j = rng.uniform(-.5, .5, (3, 3)) if seed == 1 else np.eye(3)
            m.add_exchange(a, b, [int(rng.choice([-1, 0, 1]))], (unit*j).tolist())
        c = glc.high_temperature(m, order=5, **options)
        probes = {"y": glc.spin("y"), "a": glc.spin([.3, .6, -.2])}
        c.add_static_structure_factor(probes)
        c.add_frequency_moments(probes, powers=[1, 2])
        r = c.run(threads=1)
        return [z / unit**(i+k) for k in (1, 2)
                for x, y in product(probes, repeat=2)
                for i, z in enumerate(r.frequency_moment(x, k, y, momentum=[.23]).coefficients)]

    expected = pytest.approx(solve(1.), rel=3e-11, abs=2e-13)
    assert solve(1e3) == expected
    assert solve(1e3, algorithm="abstract_graphs") == expected


def _limited_run(metric, budget, threads, spin=1, kernel=None, **options):
    # A tilted field leaves one dense block for the coupled pair.
    m = glc.model(field=[.2, .1, .4])
    a, b = m.add_spin(spin), m.add_spin(spin, [.5])
    m.add_exchange(a, b, [0], .7)
    limits = {"max_local_workspace_bytes": budget}
    if kernel is not None:
        options["algorithm"] = "abstract_graphs"
        limits["thermal_graph_kernel"] = kernel
    c = glc.high_temperature(m, order=4, limits=limits, **options)
    probes = {k: glc.spin(k) for k in "xyz"}
    if metric == "spatial":
        c.add_expectation(probes)
        for k in probes:
            c.add_susceptibility(k, spatial=True)
    elif metric == "moments":
        c.add_frequency_moments(probes, powers=[1, 2])
    elif metric == "fisher":
        c.add_quantum_fisher_information(probes)
    else:
        c.add_static_structure_factor(probes)
    try:
        r = c.run(threads=threads)
    except (RuntimeError, ValueError) as e:
        assert "max_local_workspace_bytes" in str(e)
        return None
    if kernel == "general":
        assert r["kernel"] == "matrix_site_graph"
    return r.get("kernel", "default")


@pytest.mark.parametrize("route", ["spin", "general", "local", "quad"])
@pytest.mark.parametrize("metric", ["equal_time", "spatial", "moments", "fisher"])
def test_workspace_limit_is_divided_once(metric, route):
    if not glc.has_openmp:
        pytest.skip("requires OpenMP")
    if route == "quad" and not glc.has_quad:
        pytest.skip("requires quad")
    options = {"spin": {}, "general": dict(kernel="general"),
               "local": dict(backend="local"), "quad": dict(arithmetic="quad")}[route]

    # Find the per-worker boundary without assuming a scalar size. The
    # local thermodynamics pass leases three matrices from the shared pool.
    # At two workers even the two-matrix measurement sets the tighter limit.
    base = 2 if route == "local" else 1
    low, high = 0, 1 << 18
    assert _limited_run(metric, base*high, base, **options)
    while high - low > 1:
        mid = (low + high) // 2
        if _limited_run(metric, base*mid, base, **options):
            high = mid
        else:
            low = mid
    for threads in (2, 4):
        assert _limited_run(metric, threads*high, threads, **options)
        assert not _limited_run(metric, threads*high - 1, threads, **options)


@pytest.mark.parametrize("matrices", [14, 24, 40, 80])
def test_automatic_spatial_kernel_fits_shared_limit(matrices):
    threads = 4 if glc.has_openmp else 1
    budget = threads*matrices*32*25**2
    chosen = _limited_run("spatial", budget, threads, spin=2, kernel="auto")
    assert chosen == _limited_run("spatial", budget//threads, 1, spin=2, kernel="auto")
    assert chosen in ("local_product_graph", "matrix_site_graph")


def test_spatial_response_energy_units():
    # The tilted chain has vanishing finite coefficients with nonzero roundoff
    # after subtraction. A susceptibility at beta^n has n-1 factors of H.
    def solve(unit, **options):
        m = glc.model(field=[.2*unit, 0, .4*unit])
        a = m.add_spin(.5)
        m.add_exchange(a, a, [1], .7*unit)
        c = glc.high_temperature(m, order=7, **options)
        c.add_expectation({"a": glc.spin([.3, .6, -.2]), "y": glc.spin("y")})
        c.add_susceptibility("a", "y", spatial=True)
        r = c.run(threads=1)
        chi = r.susceptibility("a", "y", momentum=[.137])
        return ([z / unit**max(0, n-1) for n, z in enumerate(chi.coefficients)] +
                [z / unit**n for n, z in enumerate(r.log_partition().coefficients)])

    expected = pytest.approx(solve(1.), rel=3e-11, abs=2e-13)
    assert solve(1e3) == expected
    assert solve(1e-3) == expected
    if glc.has_quad:
        assert solve(1e3, arithmetic="quad") == expected


@pytest.mark.parametrize("powers", [[], [1, 2]])
def test_product_autocorrelation_energy_units(powers):
    def solve(unit, **options):
        m = glc.model(field=[.2*unit, .1*unit, .4*unit])
        a, b = m.add_spin(1), m.add_spin(1, [.4])
        m.add_exchange(a, b, [0], .7*unit)
        c = glc.high_temperature(m, order=6, **options)
        probes = {"a": glc.spin([.3, .6, -.2]), "y": glc.spin("y")}
        if powers:
            c.add_frequency_moments(probes, powers=powers)
        else:
            c.add_static_structure_factor(probes)
        r = c.run(threads=1)
        if options:
            assert r["kernel"] == "local_product_graph"
        values = []
        for x, y in product(probes, repeat=2):
            for k in powers or [0]:
                s = (r.frequency_moment(x, k, y, momentum=[.23]) if k else
                     r.covariance(x, y, momentum=[.23]))
                values.extend(z / unit**(n+k) for n, z in enumerate(s.coefficients))
        return values

    expected = pytest.approx(solve(1.), rel=3e-11, abs=2e-13)
    for unit in (1e3, 1e-3):
        assert solve(unit, algorithm="abstract_graphs",
                     limits={"thermal_graph_kernel": "products"}) == expected


def test_analytic_response_prefix_energy_units():
    # The zz entry of the ordered product of the three exchange tensors
    # vanishes. Isolate the prefix check from the forbidden-power check.
    def solve(unit, use_prefix):
        m = glc.model()
        sites = [m.add_spin(1, [i/4]) for i in range(4)]
        tensors = [[[4, -2, 4], [4, 3, 3], [1, 1, 1]],
                   [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                   [[0, 1, 1], [1, -2, -3], [3, -1, 2]]]
        for a, b, j in zip(sites, sites[1:], tensors):
            m.add_exchange(a, b, [0], [[unit*x for x in row] for row in j])
        limits = dict(selection_rules=False, thermal_exact_zeros=False,
                      thermal_known_prefixes=use_prefix)
        q = glc.high_temperature(m, order=9, limits=limits).request()
        q["observable"] = dict(kind="spin", direction=Z, weights=[1, 0, 0, 1])
        r = glc.run(q)
        info = r["known_thermal_prefixes"]
        assert bool(info["embeddings"]) == use_prefix
        assert info["maximum_relative_residual"] <= 1e-9
        chi = r["series"]["susceptibility_per_cell"]["coefficients"]
        return [z / unit**max(0, n-1) for n, z in enumerate(chi)]

    raw = solve(1., False)
    assert raw[4] == pytest.approx(0., abs=1e-13)
    assert solve(1e4, True) == pytest.approx(raw, rel=3e-11, abs=2e-13)


@pytest.mark.parametrize("case,spin,order", [
    ("ising", 1, 9), ("ising", 2, 6), ("xy", .5, 7), ("heisenberg", .5, 6),
])
def test_local_backend_energy_units(case, spin, order):
    # The Ising pair has vanishing odd traces in this transverse field.
    # On the chains the raw coefficient can vanish before subtraction.
    def solve(unit, **options):
        if case == "ising":
            m = glc.model(field=[unit, 2*unit, 0])
            a, b = m.add_spin(spin), m.add_spin(spin, [.5])
            m.add_exchange(a, b, [0], [[0, 0, 0], [0, 0, 0], [0, 0, unit]])
        else:
            m = glc.model(field=[0, 0, .5*unit])
            a = m.add_spin(spin)
            xy = [[unit, 0, 0], [0, unit, 0], [0, 0, 0]]
            m.add_exchange(a, a, [1], xy if case == "xy" else unit)
        r = glc.high_temperature(m, order=order, **options).run(threads=1)
        return [z / unit**k for k, z in enumerate(r.log_partition().coefficients)]

    expected = pytest.approx(solve(1.), rel=3e-11, abs=2e-13)
    for unit in (1e-3, 1., 30., 1e2, 1e3, 1e4):
        assert solve(unit, backend="local") == expected
    if glc.has_quad:
        assert solve(1e4, backend="local", arithmetic="quad") == expected


@pytest.mark.parametrize("arithmetic", ["floating", "quad"])
@pytest.mark.parametrize("compensate", [True, False])
def test_local_thermal_dimer_ladder_units(arithmetic, compensate):
    if arithmetic == "quad" and not glc.has_quad:
        pytest.skip("requires quad")
    # Directly tracing the 64-state open XY ladder gives Z/64 =
    # 1 + 5x^2/8 + 21x^4/128 + 443x^6/18432 through x^6, x = beta J.
    # Each link between blocks sums two physical exchanges.
    expected = [log(2), 0, 5/48, 0, -1/192, 0, 53/110592]
    for unit in (1., 1e4):
        xy = [[unit, 0, 0], [0, unit, 0], [0, 0, 0]]
        pair = glc.block()
        i, j = pair.add_spin(.5), pair.add_spin(.5, position=[1/6])
        pair.add_exchange(i, j, xy)
        m = glc.model(field=[0, 0, .5*unit])
        sites = [m.add_site(pair, [k/3]) for k in range(3)]
        for a, b in zip(sites, sites[1:]):
            for leg in (i, j):
                m.add_exchange(a[leg], b[leg], [0], xy)
        c = glc.high_temperature(m, order=6, arithmetic=arithmetic,
                                 limits={"thermal_compensated_sums": compensate})
        r = c.run(threads=2 if glc.has_openmp else 1)
        assert r["local_schema"] == 1
        scaled = [z / unit**k for k, z in enumerate(r.log_partition().coefficients)]
        assert scaled == pytest.approx(expected, rel=3e-11, abs=2e-13)


def _rotated_chain(seed, backend="spin", *, order=3, symmetry=True, mode="all",
                   broken=False, limits=None, threads=1):
    # Translation by half a cell with a pi rotation about (2,1,0). This
    # mixes the unequal x and y probes and shifts the second bond's anchor.
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(seed)
    m = glc.model(field=[.26, .13, 0])
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    rotation = np.array([[.6, .8, 0], [.8, -.6, 0], [0, 0, -1]])
    exchange = .35*rng.normal(size=(3, 3))
    other = rotation @ exchange @ rotation.T
    if broken:
        other[1, 2] += .001
    bonds = [m.add_exchange(a, b, [0], exchange).bond, m.add_exchange(b, a, [1], other).bond]
    generator = dict(translation=[.5, 0, 0], rotation=np.eye(3, dtype=int), spin=rotation)
    sym = dict(enabled=True, action="explicit", generators=[generator])
    options = {"arithmetic": "quad"} if backend == "quad" else {"backend": backend}
    calc = glc.high_temperature(m, order=order, symmetry=sym if symmetry else False,
                                limits=limits or {}, **options)
    probes = dict(x=glc.spin("x", weights=[1, -.4]))
    if mode != "single":
        probes.update(y=glc.spin("y"), z=glc.spin("z"))
    if mode == "ill_conditioned":
        probes["y"] = glc.spin([1, 1e-5, 0])
    if mode == "all":
        probes["b"] = glc.bond_operator(bonds, tensors=[exchange, other])
    calc.add_static_structure_factor(probes)
    return calc.run(threads=threads)


@pytest.mark.parametrize("seed,backend", [(17, "spin"), (389, "spin"), (544, "local"),
                                          (2417, "quad")])
def test_thermal_probe_rotation_and_anchor(seed, backend):
    if backend == "quad" and not glc.has_quad:
        pytest.skip("requires quad")
    options = dict(mode="xyz", order=5) if backend == "local" else {}
    reference = _rotated_chain(seed, backend, symmetry=False, **options)
    result = _rotated_chain(seed, backend, threads=3 if glc.has_openmp else 1, **options)
    stats = result["static_calculation"]
    group = result["symmetry"]["passes"]["spatial_covariance"]
    assert 0 < stats["symmetry_hits"] == group["clusters_reused"]
    assert stats["finite_solves"] < reference["static_calculation"]["finite_solves"]
    assert stats["placements"] == reference["static_calculation"]["placements"]
    names = "xyz" if options else "xyzb"
    for u, v in product(names, repeat=2):
        for q in (0., .179, -.37):
            actual = result.static_structure_factor(u, v, momentum=[q]).coefficients
            expected = reference.static_structure_factor(u, v, momentum=[q]).coefficients
            assert actual == pytest.approx(expected, abs=2e-14, rel=2e-13)


def test_thermal_probe_guards():
    # The Hamiltonian has the generator but x alone is not closed under it.
    partial = _rotated_chain(7, mode="single", order=5)
    assert partial["static_calculation"]["symmetry_hits"] == 0
    assert partial["symmetry"]["passes"]["spatial_covariance"]["verified_operations"] == 1
    # This basis closes but reconstructing a rotated vector would
    # amplify rounding errors in the original traces.
    unstable = _rotated_chain(7, mode="ill_conditioned", order=5)
    assert unstable["symmetry"]["passes"]["spatial_covariance"]["verified_operations"] == 2
    assert unstable["static_calculation"]["symmetry_hits"] == 0
    with pytest.raises(ValueError, match="exchange_tensor"):
        _rotated_chain(7, broken=True)
    reference = _rotated_chain(7, symmetry=False)
    for limits in (dict(thermal_orbits=False), dict(thermal_graphs=False),
                   dict(worker_batch_size=1, kernel_cache_bytes=1)):
        direct = _rotated_chain(7, limits=limits)
        assert direct["static_calculation"]["symmetry_hits"] == 0
        assert direct["static_structure"] == reference["static_structure"]
    # A full batch can use an earlier result even with no room to retain
    # the weight beyond its batch. A later batch must safely recompute it.
    small = _rotated_chain(7, limits=dict(worker_batch_size=67, kernel_cache_bytes=1))
    assert small["static_calculation"]["symmetry_hits"] > 0
    for u, v in product("xyzb", repeat=2):
        actual = small.static_structure_factor(u, v, momentum=[.23]).coefficients
        expected = reference.static_structure_factor(u, v, momentum=[.23]).coefficients
        assert actual == pytest.approx(expected, abs=2e-14, rel=2e-13)


def test_thermal_batch_graph_hits():
    # No space group. Equal graph keys in one worker batch should cost
    # exactly as many finite traces as successive single-job cache lookups.
    m = glc.model(glc.unit_cell([1, 0], [0, 1]))
    a = m.add_spin(.5)
    for d in ([1, 0], [0, 1]):
        m.add_exchange(a, a, d, 1)

    def solve(size):
        c = glc.high_temperature(m, order=5, limits=dict(worker_batch_size=size))
        c.add_static_structure_factor(AXES)
        return c.run(threads=4 if glc.has_openmp else 1)

    sequential, batched = solve(1), solve(128)
    one, many = [r["static_calculation"] for r in (sequential, batched)]
    assert many["batch_hits"] > one["batch_hits"] == 0
    for key in ("graph_hits", "finite_solves", "placements"):
        assert one[key] == many[key]
    assert sequential["static_structure"] == batched["static_structure"]


@pytest.mark.skipif(not glc.has_spglib, reason="requires spglib discovery")
@pytest.mark.parametrize("action", ["fixed", "axial", "spin_space"])
def test_thermal_probe_discovery(action):
    # Two basis sites, an off-axis field and a half translation. The field
    # restricts the point group, but cannot break the half translation.
    m = glc.model(field=[.13, .17, .19])
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], 1)
    m.add_exchange(b, a, [1], 1)

    def solve(symmetry, threads):
        c = glc.high_temperature(m, order=5, symmetry=symmetry)
        c.add_static_structure_factor(AXES)
        return c.run(threads=threads)

    sym = dict(enabled=True, action=action)
    reference = solve(False, 1)
    serial = solve(sym, 1)
    parallel = solve(sym, 4 if glc.has_openmp else 1)
    assert serial["static_structure"] == parallel["static_structure"]
    for key in ("symmetry_hits", "batch_hits", "graph_hits", "finite_solves"):
        assert serial["static_calculation"][key] > 0
    for key in ("symmetry_hits", "graph_hits", "finite_solves"):
        assert serial["static_calculation"][key] == parallel["static_calculation"][key]
    for u, v in product(AXES, repeat=2):
        for d in range(-3, 4):
            expected = reference.connected_correlation((u, 0), (v, 1), [d])
            actual = parallel.connected_correlation((u, 0), (v, 1), [d])
            assert actual == pytest.approx(expected, abs=2e-14, rel=2e-13)
