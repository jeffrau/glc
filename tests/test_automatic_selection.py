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
