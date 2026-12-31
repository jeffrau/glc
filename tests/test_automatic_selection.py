"""Exercise automatic eligibility independently of the availability of a forced route."""

import math

import glc
import pytest


def thermal(spin, request, kernel, field=0):
    """Keep lattice, Hamiltonian, source, order and thread count fixed across routes."""
    m = glc.model(field=[0, 0, field])
    a = m.add_spin(spin)
    exchange = [[1, 0, 0], [0, 1, 0], [0, 0, .5 if request == "fourth" else 1]]
    link = m.add_exchange(a, a, [1], exchange)
    opts = {}
    if kernel != "embedded":
        opts["algorithm"] = "abstract_graphs"
        if kernel != "omitted":
            opts["limits"] = {"thermal_graph_kernel": kernel}
    calc = glc.high_temperature(m, order=6 if request == "fourth" else 4,
                                field_order=4 if request == "fourth" else 2, **opts)
    if request == "onsite":
        d = int(2 * spin + 1)
        probe = glc.onsite([[[int(i == j == 0) for j in range(d)] for i in range(d)]])
    elif request in ("bond", "mean"):
        probe = glc.bond_operator(link.bond, 1)
    else:
        probe = glc.spin("x")
    if request == "mean":
        calc.add_expectation("a", probe)
    else:
        calc.add_observable("a", probe)
    return calc.run(threads=1)


def compare(r, reference, kernel, request):
    assert r["algorithm"] == "abstract_graphs" and r["kernel"] == kernel
    rows = [lambda x: x.energy, lambda x: x.expectation("a")]
    if request != "mean":
        rows.append(lambda x: x.susceptibility("a"))
    if request == "fourth":
        rows.append(lambda x: x.field_derivative("a", 4))
    for read in rows:
        expected = read(reference).coefficients
        observed = read(r).coefficients
        assert len(expected) == len(observed) > 0
        assert all(math.isfinite(x) for x in expected)
        assert observed == pytest.approx(expected, abs=2e-13, rel=2e-13)


@pytest.mark.parametrize("spin", [.5, 1])
@pytest.mark.parametrize("request_kind", ["onsite", "bond", "fourth", "mean", "spin"])
def test_graph_selection(spin, request_kind):
    """The integer model test can pass even when the requested insertion is unavailable."""
    ref = thermal(spin, request_kind, "embedded")
    assert ref.get("algorithm") != "abstract_graphs"
    for choice, expected in (("general", "matrix_site_graph"), ("products", "local_product_graph")):
        compare(thermal(spin, request_kind, choice), ref, expected, request_kind)
    for mode in ("omitted", "auto", "integer"):
        if request_kind in ("mean", "spin"):
            compare(thermal(spin, request_kind, mode), ref, "integer_marked_graph", request_kind)
        else:
            if mode != "integer":
                expected = ("matrix_site_graph" if spin == .5 or request_kind == "bond"
                            else "local_product_graph")
                compare(thermal(spin, request_kind, mode), ref, expected, request_kind)
                continue
            reason = ("requires a conserved uniform source" if request_kind == "fourth"
                      else "supports spin and moment probes only")
            with pytest.raises(ValueError, match="Integer abstract_graphs " + reason):
                thermal(spin, request_kind, mode)


@pytest.mark.parametrize("spin,request_kind,expected", [
    (.5, "spin", "matrix_site_graph"),
    (1, "spin", "local_product_graph"),
    (1, "bond", "matrix_site_graph"),
])
def test_field_changes_selection(spin, request_kind, expected):
    ref = thermal(spin, request_kind, "embedded", .25)
    compare(thermal(spin, request_kind, "auto", .25), ref, expected, request_kind)
    reason = ("Integer abstract_graphs supports spin and moment probes only"
              if request_kind == "bond" else "abstract_graphs requires zero field")
    with pytest.raises(ValueError, match=reason):
        thermal(spin, request_kind, "integer", .25)


def square(order, mean=True, band=True, response=True):
    cfg = glc.load_example("neel_square")
    cfg["symmetry"] = {"enabled": False}
    cfg["expansion"] = dict(kind="ising", order=order, excitations=band,
                            reference_axes=[[0, 0, 1], [0, 0, -1]])
    if response:
        cfg["static_response"] = dict(A=cfg["observable"])
    if not mean:
        del cfg["observable"]
    return cfg


def forced(cfg, algorithm):
    return dict(cfg, expansion=dict(cfg["expansion"], algorithm=algorithm))


def same_ground(actual, control):
    assert actual["series"].keys() == control["series"].keys()
    for name in control["series"]:
        assert actual.series(name).coefficients == pytest.approx(
            control.series(name).coefficients, abs=2e-13, rel=2e-13)
    if "hopping" in control:
        a, b = actual.hopping, control.hopping
        zeros = [0] * (control["computed_order"] + 1)
        for key in a.keys() | b.keys():
            assert a.get(key, zeros) == pytest.approx(b.get(key, zeros), abs=2e-13, rel=2e-13)


@pytest.mark.parametrize("mean", [False, True])
@pytest.mark.parametrize("band", [False, True])
@pytest.mark.parametrize("response", [False, True])
def test_ising_combinations(mean, band, response):
    cfg = square(2, mean, band, response)
    r = glc.run(cfg)
    ref = glc.run(forced(cfg, "clusters"))
    assert (r["algorithm"], ref["algorithm"]) == ("sites", "clusters")
    if response:
        assert r["static_calculation"]["algorithm"] == "sites"
        assert ref["static_calculation"]["algorithm"] == "clusters"
    same_ground(r, ref)


@pytest.mark.parametrize("arithmetic", ["floating", "quad"])
def test_ising_combined_budget(arithmetic):
    if arithmetic == "quad" and not glc.has_quad:
        pytest.skip("requires quad")
    cfg = square(4)
    # The interaction route would enumerate millions of supports.
    cfg["limits"] = dict(max_clusters=512)
    r = glc.run(cfg, arithmetic=arithmetic, threads=2 if glc.has_openmp else 1)
    assert "algorithm" not in r["input"]["expansion"]
    assert r["algorithm"] == r["static_calculation"]["algorithm"] == "sites"
    assert r["static_calculation"]["finite_solves"] == 9
    assert len(r.hopping) == 50
    assert r.static_response().susceptibility.coefficients[2] == pytest.approx(4/27)
    for method in ("sites", "abstract_graphs"):
        ref = glc.run(forced(cfg, method), arithmetic=arithmetic, threads=1)
        assert ref["algorithm"] == ref["static_calculation"]["algorithm"] == method
        same_ground(r, ref)
    with pytest.raises((ValueError, RuntimeError), match="max_clusters"):
        glc.run(forced(cfg, "clusters"), arithmetic=arithmetic)
    with pytest.raises((ValueError, RuntimeError), match="max_clusters"):
        glc.run(dict(cfg, limits=dict(max_clusters=1)), arithmetic=arithmetic)


@pytest.mark.parametrize("case", ["parity", "many", "double", "disabled", "dynamics",
                                  "contact", "single", "levels"])
def test_independent_passes(case):
    cfg = square(2)
    source = cfg["static_response"]
    if case == "parity":
        source["wavevector"] = [.5, 0, 0]
    elif case == "many":
        cfg["static_structure"] = dict(probes=[dict(cfg["observable"], name="z"),
                                               dict(kind="spin", direction=[1, 0, 0], name="x")])
    elif case in ("double", "single"):
        source["A"] = dict(kind="bond", bond_indices=[0],
                           tensor=[[1, 0, 0] if case == "double" else [0, 0, 1],
                                   [0, 0, 0], [0, 0, 0]])
    elif case == "disabled":
        cfg["limits"] = dict(site_graphs=False)
    elif case == "dynamics":
        cfg["dynamics"] = dict(probes=[dict(kind="spin", direction=[1, 0, 0])])
    elif case == "contact":
        source.update(B=cfg["observable"], a_power=1, b_power=1)
    elif case == "levels":
        cfg["expansion"]["excitation_levels"] = "all"
    r = glc.run(cfg)
    fallback = case in ("parity", "many", "double", "disabled")
    assert r["algorithm"] == ("clusters" if case == "dynamics" else "sites")
    assert r["static_calculation"]["algorithm"] == ("clusters" if fallback else "sites")
    if fallback:
        with pytest.raises(ValueError, match="interaction clusters|site_graphs"):
            glc.run(forced(cfg, "sites"))
    ref = glc.run(forced(cfg, "clusters"))
    same_ground(r, ref)
    if case == "many":
        for probe in ("x", "z"):
            assert r.covariance(probe, probe, momentum=[.17, .11]).coefficients == pytest.approx(
                ref.covariance(probe, probe, momentum=[.17, .11]).coefficients)
    if case == "dynamics" and glc.has_spglib:
        cfg["symmetry"]["enabled"] = True
        for info in (glc.symmetry(cfg), glc.run(cfg)["symmetry"]):
            assert set(info["passes"]) == {"ground", "site_curvature"}


@pytest.mark.parametrize("order,power", [(13, None), (11, 0), (3, 10)])
def test_integer_order_eligibility(order, power):
    m = glc.model()
    a, b = m.add_spin(1), m.add_spin(1, [.5])
    m.add_exchange(a, b, [0], 1)

    def solve(kernel):
        c = glc.high_temperature(m, order=order, algorithm="abstract_graphs",
                                 limits={"thermal_graph_kernel": kernel})
        if power == 0:
            c.add_static_structure_factor({"z": glc.spin("z")})
        elif power:
            c.add_frequency_moments({"z": glc.spin("z")}, powers=[power])
        return c.run()

    r, ref = solve("auto"), solve("general")
    assert r["kernel"] == ref["kernel"] == "matrix_site_graph"
    same_ground(r, ref)
    if power == 0:
        def read(x):
            return x.covariance("z", "z", momentum=[.27]).coefficients
    elif power:
        def read(x):
            return x.frequency_moment("z", power, momentum=[.27]).coefficients
    if power is not None:
        assert read(r) == pytest.approx(read(ref))
    with pytest.raises(ValueError, match="order"):
        solve("integer")


@pytest.mark.parametrize("measurement", ["equal", "moments", "fisher"])
def test_onsite_probes_in_thermal_graphs(measurement):
    m = glc.model()
    a = m.add_spin(1)
    m.add_exchange(a, a, [1], 1)
    probes = {"z": glc.onsite([[[1, 0, 0], [0, 0, 0], [0, 0, -1]]])}

    def solve(kernel):
        opts = {} if kernel is None else dict(algorithm="abstract_graphs",
                                                limits={"thermal_graph_kernel": kernel})
        c = glc.high_temperature(m, order=3, **opts)
        if measurement == "equal":
            c.add_static_structure_factor(probes)
        elif measurement == "moments":
            c.add_frequency_moments(probes, powers=[0, 1, 2])
        else:
            c.add_quantum_fisher_information(probes)
        return c.run()

    r, ref = solve("auto"), solve(None)
    expected = "matrix_site_graph" if measurement == "fisher" else "local_product_graph"
    assert r["kernel"] == expected
    with pytest.raises(ValueError, match="spin and moment"):
        solve("integer")

    def rows(result):
        if measurement == "equal":
            yield result.covariance("z", "z", momentum=[.22])
        elif measurement == "moments":
            for k in range(3):
                yield result.frequency_moment("z", k, momentum=[.22])
        else:
            yield result.qfi("z", momentum=[.22])
    for x, y in zip(rows(r), rows(ref), strict=True):
        assert x.coefficients == pytest.approx(y.coefficients, abs=2e-13, rel=2e-13)


@pytest.mark.parametrize("weights,conserved", [([1, 1], False), ([2, 1], True), ([0, 0], True)])
def test_derivative_uses_physical_moment(weights, conserved):
    m = glc.model()
    a = m.add_spin(.5, g=1)
    b = m.add_spin(.5, [.5], g=2)
    m.add_exchange(a, b, [0], 1)
    m.add_exchange(b, a, [1], .5)

    def solve(method):
        c = glc.high_temperature(m, order=6, field_order=4, algorithm=method)
        c.add_observable("M", glc.moment("z", weights=weights))
        return c.run()

    r, ref = solve("abstract_graphs"), solve("clusters")
    assert r["kernel"] == ("integer_marked_graph" if conserved else "matrix_site_graph")
    assert r.field_derivative("M", 4).coefficients == pytest.approx(
        ref.field_derivative("M", 4).coefficients, abs=2e-13, rel=2e-13)


def _network(spin=.5, *, field=0, diagonal=(1, 1, 1), branch=True):
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, field])
    a = m.add_spin(spin)
    tensor = [[x if i == j else 0 for j in range(3)] for i, x in enumerate(diagonal)]
    for d in ([[1, 0], [0, 1]] if branch else [[1, 0]]):
        m.add_exchange(a, a, d, tensor)
    return m


@pytest.mark.parametrize("spin,diagonal", [(.5, (1, 1, 1)), (1, (1, 1, 0)), (1.5, (1, -.5, 1))])
def test_automatic_thermal_network(spin, diagonal):
    m = _network(spin, diagonal=diagonal)
    c = glc.high_temperature(m, order=5, symmetry=False)
    c.add_observable("z", glc.spin("z"))
    cfg = c.request()
    expected = glc.run(forced(cfg, "clusters"))
    assert expected["algorithm"] == "clusters" and "enumeration" in expected
    for threads in ([1, 2] if glc.has_openmp else [1]):
        r = glc.run(cfg, threads=threads)
        assert "algorithm" not in r["input"]["expansion"]
        assert r["algorithm"] == "abstract_graphs" and r["kernel"] == "integer_marked_graph"
        assert r["worker_threads"] == threads
        assert r["abstract_graphs"]["embeddable"] == r["cluster_count"]
        same_ground(r, expected)
        same_ground(r, glc.run(forced(cfg, "abstract_graphs")))


def _marked_network():
    m = glc.model(glc.unit_cell([1, 0], [.5, 1]))
    a, b, c = [m.add_spin(.5, pos) for pos in ([0, 0], [.5, 0], [0, .5])]
    for x, y, d in ((a, b, [-1, 0]), (a, c, [0, -1]), (b, c, [1, -1])):
        m.add_exchange(x, y, [0, 0], 1)
        m.add_exchange(x, y, d, 1)
    calc = glc.high_temperature(m, order=4, symmetry=False)
    spin = glc.spin("z")
    calc.add_observable("z", spin)
    calc.add_static_structure_factor({"z": spin}, momenta=[[0, 0], [.23, -.37]])
    return calc.request()


def test_automatic_thermal_spatial_rows():
    cfg = _marked_network()
    r = glc.run(cfg)
    assert r["kernel"] == "integer_marked_graph"
    assert r["static_calculation"]["enumeration_reduction"].startswith("abstract graphs")
    ref = glc.run(forced(cfg, "clusters"))
    same_ground(r, ref)

    def table(result):
        return {(e["a"], e["b"], tuple(e["delta"])): [complex(*z) for z in e["coefficients"]]
                for e in result["static_structure"]["covariance"]}

    a, b = table(r), table(ref)
    assert a.keys() == b.keys() and len(a) > 100
    for key in a:
        assert a[key] == pytest.approx(b[key], abs=2e-13)


def test_automatic_thermal_limits():
    cfg = _marked_network()
    default = glc.run(dict(cfg, limits={"max_clusters": None}))
    assert default["algorithm"] == "abstract_graphs"
    for limit in (dict(max_states=16), dict(max_local_workspace_bytes=65536),
                  dict(max_support_workspace_bytes=1 << 22), dict(max_clusters=10000),
                  dict(thermal_graphs=False)):
        r = glc.run(dict(cfg, limits=limit))
        assert r["algorithm"] == "clusters"
        same_ground(r, default)
    with pytest.raises((ValueError, RuntimeError), match="max_states"):
        glc.run(forced(dict(cfg, limits=dict(max_states=16)), "abstract_graphs"))
    with pytest.raises((ValueError, RuntimeError), match="max_clusters"):
        glc.run(dict(cfg, limits=dict(max_clusters=1)))
    with pytest.raises(ValueError, match="thermal_graph_kernel"):
        glc.run(dict(cfg, limits=dict(thermal_graph_kernel="integer")))


@pytest.mark.parametrize("case", ["chain", "field", "overflow", "matrix", "small", "finite",
                                   "off_diagonal", "nonconserved", "quad"])
def test_thermal_ordinary_routes(case):
    if case == "quad" and not glc.has_quad:
        pytest.skip("requires quad")
    m = _network(field=.25 if case == "field" else 0, branch=case != "chain",
                 diagonal=(1, .5, .25) if case == "nonconserved" else (1, 1, 1))
    if case == "finite":
        m = glc.model()
        a = m.add_spin(.5)
        for j in range(3):
            m.add_exchange(a, m.add_spin(.5, [.25*j]), [1], 1)
    n = {"chain": 12, "small": 3, "overflow": 6}.get(case, 4)
    c = glc.high_temperature(m, order=n, field_order=4 if case == "nonconserved" else 2)
    c.add_observable("q", glc.onsite([[[0, 1], [1, 0]]]) if case == "matrix" else glc.spin("z"))
    cfg = c.request()
    if case == "off_diagonal":
        cfg["model"]["bonds"][0]["J"][0][1] = .2
    if case == "overflow":
        for bond in cfg["model"]["bonds"]:
            bond["J"][2][2] = 2.0**-19
        with pytest.raises((ValueError, RuntimeError, OverflowError), match="128-bit"):
            glc.run(forced(cfg, "abstract_graphs"))
    kw = dict(arithmetic="quad") if case == "quad" else {}
    r = glc.run(cfg, **kw)
    assert r["algorithm"] == "clusters"
    same_ground(r, glc.run(forced(cfg, "clusters"), **kw))


@pytest.mark.parametrize("branch,spin,n,expected", [
    (False, .5, 6, "clusters"), (False, .5, 8, "abstract_graphs"),
    (False, 1, 6, "abstract_graphs"), (True, .5, 4, "abstract_graphs")])
def test_high_field_automatic_compact(branch, spin, n, expected):
    m = _network(spin, field=.375, diagonal=(-1, 0, 0), branch=branch)
    c = glc.high_field(m, order=n)
    c.add_excitations()
    cfg = c.request()
    r = glc.run(cfg)
    assert "algorithm" not in r["input"]["expansion"]
    assert r["algorithm"] == expected
    if expected == "abstract_graphs":
        assert r["induced_kernels"]["indexed_operators"] > 0
    for alg in ("clusters", "abstract_graphs"):
        ref = glc.run(forced(cfg, alg), threads=2 if glc.has_openmp else 1)
        assert ref["algorithm"] == alg
        same_ground(r, ref)


def test_high_field_automatic_controls():
    c = glc.high_field(_network(field=2, diagonal=(1, 0, 0), branch=False), order=8)
    c.add_excitations()
    cfg = c.request()
    r = glc.run(cfg)
    assert r["algorithm"] == "abstract_graphs"
    assert glc.run(cfg, order=4)["algorithm"] == "clusters"
    for option in ("compact_states", "site_graphs", "induced_optimizations",
                   "reference_certificate", "excitation_graphs"):
        ref = glc.run(dict(cfg, limits={option: False}))
        assert ref["algorithm"] == "clusters"
        same_ground(r, ref)
    if glc.has_spglib:
        assert glc.run(cfg, symmetry=True)["algorithm"] == "clusters"


@pytest.mark.parametrize("measurement", ["spatial", "fisher", "moments"])
def test_automatic_marked_requests(measurement):
    c = glc.high_temperature(_network(diagonal=(1, 1, -.5)), order=4)
    probes = dict(x=glc.spin([.6, 0, .8]))
    if measurement == "spatial":
        c.add_expectation(probes)
        c.add_susceptibility("x", spatial=True)
    elif measurement == "fisher":
        c.add_quantum_fisher_information(probes)
    else:
        c.add_frequency_moments(probes, powers=[0, 1, 2])
    cfg = c.request()
    r = glc.run(cfg)
    assert r["kernel"] == "integer_marked_graph"
    q = [.32, -.43]

    def rows(result):
        if measurement == "spatial":
            yield result.susceptibility("x", momentum=q)
        elif measurement == "fisher":
            yield result.qfi("x", momentum=q)
        else:
            for k in range(3):
                yield result.frequency_moment("x", k, momentum=q)

    for alg in ("clusters", "abstract_graphs"):
        ref = glc.run(forced(cfg, alg))
        same_ground(r, ref)
        for x, y in zip(rows(r), rows(ref), strict=True):
            assert x.coefficients == pytest.approx(y.coefficients, abs=2e-13, rel=2e-13)
    if measurement == "moments":
        # Four exchange insertions alone fit 32 states. Power two needs
        # a larger upper bound, even when a particular sector is smaller.
        with pytest.raises(RuntimeError, match="max_states"):
            glc.run(dict(cfg, limits={"max_states": 64}))
        assert glc.run(dict(cfg, limits={"max_states": 128}))["kernel"] == "integer_marked_graph"


def test_thermal_colouring_includes_frequency_power():
    # A decorated chain with five exchange values and repetition at site 0.
    m = glc.model()
    a, b, c, d, e, f = [m.add_spin(.5, [i / 6]) for i in range(6)]
    for u, v, value in ((a, b, 1), (b, c, 2), (c, d, -1), (d, e, -2), (a, f, 1)):
        m.add_exchange(u, v, [0], value)
    m.add_exchange(e, a, [1], 3)
    calc = glc.high_temperature(m, order=4)
    assert calc.run()["algorithm"] == "abstract_graphs"
    calc.add_frequency_moments(dict(z=glc.spin("z")), powers=[2])
    assert calc.run()["algorithm"] == "clusters"
