"""Exchange ratios and rational sources of the abstract graph solver."""
from fractions import Fraction as F

import pytest
import glc

GRAPH = "abstract_graphs"


def diag(x, y, z):
    return [[x, 0, 0], [0, y, 0], [0, 0, z]]


def chain(near, far=None, spin=.5):
    m = glc.model()
    a = m.add_spin(spin)
    m.add_exchange(a, a, [1], near)
    if far is not None:
        m.add_exchange(a, a, [2], far)
    return m


def spatial(m, algorithm):
    c = glc.high_temperature(m, order=5, algorithm=algorithm)
    c.add_expectation({"x": glc.spin("x"), "z": glc.spin("z")})
    for axis in "xz":
        c.add_susceptibility(axis, spatial=True)
    c.add_covariances()
    return c.run()


@pytest.mark.parametrize("spin", [.5, 1])
@pytest.mark.parametrize("near,far", [(1., .1), (1., .3), (1., .7), (1., 1/3), (1., .001),
                                      (11.6, 3.2), (diag(1., 1., .1), .3)])
def test_decimal_exchange_ratios(near, far, spin):
    m = chain(near, far, spin)
    a, b = spatial(m, GRAPH), spatial(m, "clusters")
    assert a["algorithm"] == GRAPH
    assert a.energy.coefficients == pytest.approx(b.energy.coefficients, rel=1e-12, abs=1e-14)
    for axis in "xz":
        for f in ("variance", "susceptibility"):
            left, right = [getattr(r, f)(axis, momentum=[.17]).coefficients for r in (a, b)]
            assert left == pytest.approx(right, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("far", [.1*3, 2**.5, 1e-10, .1234567])
def test_other_ratios_say_what_to_do(far):
    # .1*3 is not the double nearest 3/10. Never round it to a neighbour.
    with pytest.raises(ValueError, match="Rescale"):
        glc.high_temperature(chain(1., far), order=3, algorithm=GRAPH,
                             limits={"thermal_graph_kernel": "integer"}).run()
    direct = glc.high_temperature(chain(1., far), order=3).run()
    graph = glc.high_temperature(chain(1., far), order=3, algorithm=GRAPH).run()
    assert graph["kernel"] == "matrix_site_graph"
    assert graph.energy.coefficients == pytest.approx(direct.energy.coefficients, abs=1e-14)


@pytest.mark.skipif(not glc.has_exact, reason="optional GMP build")
@pytest.mark.parametrize("j", [diag(1, 1, 0), diag(1, F(1, 2), F(-1, 3)), 1])
@pytest.mark.parametrize("weights", [None, [1, -1], [F(1, 2), 2], [0, 0]])
@pytest.mark.parametrize("axis", "xz")
def test_rational_response_without_conservation(j, weights, axis):
    answers = []
    for algorithm in (None, GRAPH):
        m = glc.model(glc.unit_cell([1, 0], [0, 1]))
        a, b = m.add_spin(F(1, 2), [0, 0]), m.add_spin(F(1, 2), [F(1, 2), 0])
        m.add_exchange(a, b, [0, 0], j)
        m.add_exchange(b, a, [1, 0], 2)
        m.add_exchange(a, a, [0, 1], j)
        c = glc.high_temperature(m, order=5, algorithm=algorithm, arithmetic="rational")
        c.add_observable("m", glc.spin(axis, weights=weights) if weights else glc.spin(axis))
        answers.append(c.run()["series"])
    assert answers[0] == answers[1]


@pytest.mark.parametrize("spin", [.5, 1])
@pytest.mark.parametrize("tilt", [False, True])
@pytest.mark.parametrize("combined", [False, True])
def test_conserved_cumulants(spin, tilt, combined):
    # All spin directions are conserved in the isotropic case. Otherwise
    # a spatial x response must not supply the uniform z derivatives.
    m = chain(1 if tilt else diag(1, 1, .5), spin=spin)
    probes = {"M": glc.moment([.3, -.4, 1] if tilt else "z"), "Z": glc.spin("z")}
    def run(method):
        c = glc.high_temperature(m, order=4, algorithm=method)
        c.add_cumulants(probes, orders=[6, 2, 3, 1, 4, 5])
        if combined:
            c.add_expectation("X", glc.spin("x"))
            c.add_susceptibility("X", spatial=True)
            c.add_covariances()
        return c.run()
    g, ordinary = run(GRAPH), run("clusters")
    assert g["algorithm"] == GRAPH
    assert g["thermal_cumulants"]["trace_order"] == 10
    for name in probes:
        for k in range(1, 7):
            assert g.cumulant(name, k).coefficients == pytest.approx(
                ordinary.cumulant(name, k).coefficients, rel=2e-12, abs=2e-13)
    assert g.energy.coefficients == pytest.approx(ordinary.energy.coefficients)
    if combined:
        for f in ("variance", "susceptibility"):
            assert getattr(g, f)("X", momentum=[.19]).coefficients == pytest.approx(
                getattr(ordinary, f)("X", momentum=[.19]).coefficients)


@pytest.mark.parametrize("spin", [.5, 1])
def test_selected_bonds_and_spin_sources(spin):
    m = glc.model()
    a, b = m.add_spin(spin), m.add_spin(spin, [.25])
    u = m.add_exchange(a, b, [0], diag(1, -.2, .4)).bond
    v = m.add_exchange(b, a, [1], .3).bond
    m.add_exchange(a, a, [1], 1)
    def run(method):
        c = glc.high_temperature(m, order=4, algorithm=method)
        c.add_expectation("B", glc.bond_operator(v, [[.1,.2,.3],[-.1,.2,.3],[0,.3,.7]]))
        c.add_expectation("mix", glc.bond_operator([v, u], tensors=[.4,diag(1,3,-1)]))
        c.add_expectation("X", glc.spin("x"))
        c.add_susceptibility("X", spatial=True)
        return c.run()
    a, b = run(GRAPH), run("clusters")
    for key in ("B", "mix", "X"):
        assert a.expectation(key).coefficients == pytest.approx(
            b.expectation(key).coefficients, abs=1e-13)
    assert a.susceptibility("X", momentum=[.19]).coefficients == pytest.approx(
        b.susceptibility("X", momentum=[.19]).coefficients)


@pytest.mark.parametrize("spatial", [False, True])
def test_bond_susceptibility_selects_matrices(spatial):
    m = glc.model()
    a = m.add_spin(.5)
    link = m.add_exchange(a, a, [1], 1)
    c = glc.high_temperature(m, order=4, algorithm=GRAPH)
    c.add_expectation("B", glc.bond_operator(link.bond, 1))
    c.add_susceptibility("B", spatial=spatial)
    auto = c.run()
    assert auto["kernel"] == "matrix_site_graph"
    req = c.request()
    with pytest.raises(ValueError, match="bond"):
        glc.run(dict(req, limits={"thermal_graph_kernel": "integer"}))
    req["expansion"]["algorithm"] = "clusters"
    ref = glc.run(req)
    kwargs = {"momentum": [.217]} if spatial else {}
    assert auto.susceptibility("B", **kwargs).coefficients == pytest.approx(
        ref.susceptibility("B", **kwargs).coefficients, abs=1e-13)


def test_cumulant_limit_and_mask():
    for n in (4, 12):
        m = glc.model()
        a, b = m.add_spin(.5), m.add_spin(.5)
        m.add_exchange(a, b, [0], 1)
        c = glc.high_temperature(m, order=n, algorithm=GRAPH)
        c.add_cumulants({"x":glc.spin("x", weights=[1, -1] if n==4 else [1, 1])}, orders=[6])
        with pytest.raises(ValueError, match="abstract_graphs"):
            c.run()


@pytest.mark.skipif(not glc.has_exact, reason="optional GMP build")
def test_mixed_rational_source_counts_both_axes():
    m = glc.model()
    a, b = m.add_spin(F(1, 2)), m.add_spin(F(1, 2), [F(1, 3)])
    m.add_exchange(a, b, [0], diag(1, 2, 3))
    m.add_exchange(b, a, [1], 1)
    def request(algorithm, degree):
        c = glc.high_temperature(m, order=5, field_order=degree,
                                 algorithm=algorithm, arithmetic="rational")
        c.add_observable("m", glc.spin([1, 0, F(1, 2)], weights=[1, -1]))
        return c.run()
    result = request(GRAPH, 2)
    assert result["series"] == request(None, 2)["series"]
    axes = result["abstract_graphs"]["axis_passes"]
    assert [a["axes"] for a in axes] == ["z", "x"]
    assert result["finite_traces"] == sum(a["traces"] for a in axes)
    with pytest.raises(ValueError, match="conserved"):
        request(GRAPH, 3)


def test_floating_round_trip_types():
    from decimal import Decimal
    for x in (Decimal("0.1"), F(1, 10)):
        g = spatial(chain(1, x), GRAPH)
        assert g.energy.coefficients == pytest.approx(spatial(chain(1., .1), "clusters").energy.coefficients)


def test_bond_mean_native_roundtrip(tmp_path):
    import json
    m = glc.model()
    a = m.add_spin(.5)
    edge = m.add_exchange(a, a, [1], 1)
    c = glc.high_temperature(m, order=4, algorithm=GRAPH)
    c.add_expectation("link", glc.bond_operator(edge.bond, 1))
    path = tmp_path / "input.json"
    path.write_text(json.dumps(glc.native_input(c.request())))
    result = glc.run(path)
    assert result.expectation("link").coefficients == pytest.approx(result.energy.coefficients)


def test_vanishing_source_needs_no_conserved_axis():
    c = glc.high_temperature(chain(diag(1, 2, 3)), order=4, field_order=4, algorithm=GRAPH)
    c.add_observable("zero", glc.spin("x", weights=[0]))
    result = c.run()
    assert not any(result.susceptibility("zero").coefficients)
    assert not any(result.field_derivative("zero", 4).coefficients)
