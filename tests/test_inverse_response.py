"""Closed response channels against the ordinary static and hopping solvers."""
import json
import math
import os
import subprocess

import pytest

import glc


def diag(x, y, z):
    return [[x, 0, 0], [0, y, 0], [0, 0, z]]


def bilayer(lam=1, *, rung=1, imbalance=None, transverse=False):
    m = glc.model(glc.unit_cell([1, 0], [0, 1]))
    a, b = [m.add_spin(.5, [0, 0]) for _ in range(2)]
    m.add_exchange(a, b, [0, 0], rung)
    for site in (a, b):
        for step in ([1, 0], [0, 1]):
            j = imbalance if site == b and imbalance is not None else 1
            exchange = diag(j, j, j * lam)
            if transverse:
                exchange[0][2] = 1e-20
            m.add_exchange(site, site, step, exchange)
    return m, dict(blocks=[[a, b]])


def inverse(m, opts, op, q, order, *, gap=True, limits=None, **kwargs):
    c = glc.local_product(m, **opts, order=order, algorithm="inverse_response", limits=limits)
    c.add_static_response(op, wavevector=q, gap=gap)
    return c.run(**kwargs)


def equal(x, y):
    assert x.coefficients == pytest.approx(y.coefficients, abs=3e-12, rel=3e-12)


def check(m, opts, op, q, n, slope=None, **kwargs):
    c = glc.local_product(m, **opts, order=n)
    c.add_static_response(op, wavevector=q)
    c.add_excitations()
    ordinary = c.run()
    assert ordinary["algorithm"] == "clusters"
    fast = inverse(m, opts, op, q, n, **kwargs)
    assert fast["algorithm"] == "inverse_response"
    equal(fast.energy_per_cell, ordinary.energy_per_cell)
    ref = ordinary.static_response(per="cell")
    response = fast.static_response(per="cell")
    for name in ("energy_derivative", "energy_second_derivative", "susceptibility"):
        equal(getattr(response, name), getattr(ref, name))
    bands = [b.energy for b in ordinary.branches(q)]
    if slope is not None:
        bands = [b for b in bands if abs(b.coefficients[1] - slope) < 1e-10]
    assert len(bands) == 1
    equal(response.gap, bands[0])
    graph = glc.local_product(m, **opts, order=n, algorithm="abstract_graphs")
    graph.add_static_response(op, wavevector=q, gap=True)
    result = graph.run()
    assert result["algorithm"] == "abstract_graphs"
    assert result["abstract_graphs"]["topologies"] > 0
    equal(result.energy_per_cell, ordinary.energy_per_cell)
    closed = result.static_response(per="cell")
    for name in ("energy_derivative", "energy_second_derivative", "susceptibility", "gap"):
        equal(getattr(closed, name), getattr(response, name))
    return fast


@pytest.mark.parametrize("axis,lam", [("x", .4), ("y", .4), ("z", 1.6),
                                       ("x", 1), ("y", 1), ("z", 1), ("z", .4), ("x", 1.6)])
@pytest.mark.parametrize("sign", [1, -1])
def test_rotated_multiplet_and_nonlowest_branch(axis, lam, sign):
    # Specify the target by its first derivative, even when another pole is lower.
    q = [0, 0] if sign == 1 else [.5, -.5]
    m, opts = bilayer(lam, rung=1.25)
    r = check(m, opts, glc.spin(axis, weights=[-2, 2]), q, 4,
              sign * 2 * (lam if axis == "z" else 1))
    assert r.static_response().susceptibility.coefficients[0] == pytest.approx(4 / 1.25)
    assert r.static_response().gap.coefficients == r.static_response(per="cell").gap.coefficients


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5, 6])
def test_singletons_bridge_and_square(order):
    m, opts = bilayer()
    r = inverse(m, opts, glc.spin("z", weights=[1, -1]), [.5, .5], order)
    s = r.static_response()
    assert s.susceptibility.coefficients == pytest.approx(
        [1, 4, 13, 39.5, 112.8125, 313.1076388888889, 853.5167824074074][:order+1])
    assert s.gap.coefficients == pytest.approx(
        [1, -2, 0, -1.5, -1.5, -.546875, .119140625][:order+1])
    if order == 6:
        assert r["cluster_count"] == 41
        assert r["static_calculation"]["pruned_bridge_clusters"] > 0


@pytest.mark.parametrize("axis", ["x", "z"])
def test_repeated_children_and_staggered_bond_colors(axis):
    m, opts = bilayer()
    op, q = glc.spin(axis, weights=[1, -1]), [.5, 0]
    r = check(m, opts, op, q, 5)
    for settings in [dict(local_graphs=False), dict(selection_rules=False),
                     dict(selection_rules=False, local_graphs=False)]:
        other = inverse(m, opts, op, q, 5, limits=settings, threads=2 if glc.has_openmp else 1)
        equal(other.static_response().susceptibility, r.static_response().susceptibility)
        equal(other.static_response().gap, r.static_response().gap)
        equal(other.energy, r.energy)
        if not settings.get("selection_rules", True):
            assert other["cluster_count"] == 490


X = [[0, 1], [1, 0]]
Y = [[0, -1j], [1j, 0]]
Z = [[1, 0], [0, -1]]


def two_level(terms, *, name="X", delta=2, dimension=1):
    axes = [[int(i == j) for i in range(dimension)] for j in range(dimension)]
    m = glc.model(glc.unit_cell(*axes))
    a = m.add_local([[0, 0], [0, delta]], {"X": X, "Y": Y, "Z": Z}, [0]*dimension)
    for shift, k, value in terms:
        m.add_product(a, k, a, k, shift, value)
    return m, glc.operator(a, name)


@pytest.mark.parametrize("name", ["X", "Y"])
@pytest.mark.parametrize("sign", [1, -1])
def test_one_dimensional_exact_pole(name, sign):
    m, op = two_level([([-1], name, .3)], name=name, delta=1.7)
    q = [0 if sign > 0 else .5]
    check(m, {}, op, q, 6)
    r = inverse(m, {}, op, q, 11)
    with pytest.raises(ValueError, match="per='cell'"):
        r.static_response()
    # Exact transverse Ising chain at the two real momenta.
    gap = r.static_response(per="cell").gap.coefficients
    assert gap == pytest.approx([1.7, sign*.6] + [0]*10, abs=5e-12)


@pytest.mark.parametrize("steps,q", [
    ([([1], .2), ([-2], -.17)], [.5]),
    ([([1, 0], .2), ([0, 1], -.14), ([-1, 1], .19)], [0, .5]),
    ([([1, 0, 0], .22), ([0, 1, 0], .08), ([0, 0, -1], -.15)], [.5, 0, .5])])
def test_alternative_geometries(steps, q):
    m, op = two_level([(d, "X", j) for d, j in steps], dimension=len(q))
    check(m, {}, op, q, 4)


def test_three_levels_distinct_edge_types_and_excited_transitions():
    m = glc.model()
    a = m.add_local(diag(-1, .5, 1.25), {"p": [[0,1,0],[1,0,0],[0,0,0]],
                                         "u": [[0,0,1],[0,0,0],[1,0,0]],
                                         "v": [[0,0,0],[0,0,1],[0,1,0]]})
    for d, j in [(1, .31), (-2, -.08)]:
        m.add_product(a, "p", a, "p", [d], j)
        m.add_product(a, "u", a, "u", [d], .17)
        m.add_product(a, "v", a, "v", [d], -.24)
    check(m, {}, glc.operator(a, "p"), [.5], 5)


def test_static_only_and_resonance():
    m = glc.model()
    a = m.add_local(diag(0, 1, 2), {"t": [[0,0,1],[0,0,0],[1,0,0]]})
    m.add_product(a, "t", a, "t", [1], -.12)
    op = glc.operator(a, "t")
    ordinary = glc.local_product(m, order=5)
    ordinary.add_static_response(op)
    r = inverse(m, {}, op, None, 5, gap=False)
    equal(r.static_response(per="cell").susceptibility,
          ordinary.run().static_response(per="cell").susceptibility)
    with pytest.raises(ValueError, match="gap=True"):
        _ = r.static_response(per="cell").gap
    with pytest.raises(ValueError, match="resonate"):
        inverse(m, {}, op, None, 5)


@pytest.mark.parametrize("opts", [dict(imbalance=math.nextafter(1, 2)), dict(transverse=True)])
def test_broken_selection_rules_fail(opts):
    m, spec = bilayer(**opts)
    with pytest.raises(ValueError, match="inverse_response"):
        inverse(m, spec, glc.spin("z", weights=[1, -1]), [.5, .5], 3)


@pytest.mark.parametrize("extra", ["Y", "Z"])
def test_mixed_channel_or_nonzero_endpoint(extra):
    m, op = two_level([([1], "X", .2), ([1], extra, 1e-20)])
    with pytest.raises(ValueError, match="inverse_response"):
        inverse(m, {}, op, [0], 3)


@pytest.mark.parametrize("key", ["max_clusters", "max_local_workspace_bytes",
                                  "max_support_workspace_bytes", "max_states"])
def test_respects_limits(key):
    m, opts = bilayer()
    with pytest.raises((RuntimeError, ValueError), match=key):
        inverse(m, opts, glc.spin("z", weights=[1, -1]), [.5, .5], 4, limits={key: 1})


def test_rejections():
    m, opts = bilayer()
    c = glc.local_product(m, **opts, order=3, algorithm="inverse_response")
    with pytest.raises(ValueError, match="add_static_response"):
        c.add_excitations()
    with pytest.raises(ValueError, match="add_static_response"):
        c.run()
    c.add_static_response(glc.spin("z", weights=[1, -1]))
    cfg = c.request()
    with pytest.raises(ValueError, match="gap"):
        glc.local_product(m, **opts, order=3).add_static_response(glc.spin("z"), gap=True)
    with pytest.raises(ValueError, match="one block"):
        inverse(m, {}, glc.spin("z"), None, 3)
    for patch in [dict(a_power=1), dict(gap="yes"), dict(kind="twist"),
                  dict(wavevector=[.25, 0]), dict(A=dict(kind="spin", direction=[0, 0, 1]))]:
        with pytest.raises(ValueError):
            glc.run(dict(cfg, static_response=dict(cfg["static_response"], **patch)))
    with pytest.raises(ValueError):
        glc.run(dict(cfg, expansion=dict(cfg["expansion"], excitations=True)))


def test_save_and_cli(tmp_path):
    m, opts = bilayer()
    c = glc.local_product(m, **opts, order=4, algorithm="inverse_response")
    c.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=[.5, .5], gap=True)
    r = c.run()
    assert r["input"]["static_response"]["gap"] is True
    path = tmp_path / "result.json"
    r.save(path)
    assert glc.Result.load(path).static_response().gap.coefficients == r.static_response().gap.coefficients
    if cli := os.getenv("GLC_TEST_BINARY"):
        path.write_text(json.dumps(glc.native_input(c.request())))
        raw = json.loads(subprocess.check_output([cli, "run", path]))
        assert raw["series"] == r["series"]


def four_level(delta=1, *, reverse=False):
    # Off-diagonal links between excited levels identify two level
    # characters without coupling either endpoint directly to the reference.
    def transition(i, j):
        return [[int((a, b) in ((i, j), (j, i))) for b in range(4)] for a in range(4)]
    m = glc.model()
    levels = [0, 1, delta, 2.75]
    h = [[v if i == j else 0 for j in range(4)] for i, v in enumerate(levels)]
    a = m.add_local(h, {"x": transition(0, 1), "y": transition(0, 3),
                        "u": transition(1, 3), "v": transition(2, 3)})
    for step in [1, 2]:
        m.add_product(a, "x", a, "x", [step], .23)
        m.add_product(a, "y", a, "y", [step], -.31)
        m.add_product(a, "u", a, "v", [-step if reverse else step], .34)
    return m, glc.operator(a, "x")


def test_degenerate_active_sector_rejected_only_for_gap():
    m, op = four_level()
    with pytest.raises(ValueError, match="not isolated"):
        inverse(m, {}, op, [.5], 3)
    c = glc.local_product(m, order=4)
    c.add_static_response(op, wavevector=[.5])
    r = inverse(m, {}, op, [.5], 4, gap=False)
    equal(c.run().static_response(per="cell").susceptibility,
          r.static_response(per="cell").susceptibility)


def test_oriented_edges_and_inversion():
    m, op = four_level(1.7)
    original = check(m, {}, op, [.5], 5)
    m, op = four_level(1.7, reverse=True)
    reverse = check(m, {}, op, [.5], 5)
    for key in original.series_names:
        equal(original.series(key), reverse.series(key))


def test_unit_rescaling_and_probe_normalization():
    for scale in (2.0**-10, 2.0**10):
        m, op = two_level([([1], "X", .25 * scale)], delta=2 * scale)
        r = inverse(m, {}, op, [.5], 6)
        s = r.static_response(per="cell")
        assert s.susceptibility.coefficients[0] * scale == pytest.approx(1)
        assert s.gap.coefficients[0] / scale == pytest.approx(2)
        assert s.gap.coefficients[1] / scale == pytest.approx(-.5)


def test_no_links_and_exact_cancellation():
    for terms in [[], [([1], "Y", .0625), ([-1], "Y", -.0625)]]:
        m, op = two_level(terms)
        r = inverse(m, {}, op, [0], 5)
        s = r.static_response(per="cell")
        assert s.susceptibility.coefficients == (1, 0, 0, 0, 0, 0)
        assert s.gap.coefficients == (2, 0, 0, 0, 0, 0)


def test_disallowed_options_and_combined_workspace():
    m, opts = bilayer()
    op = glc.spin("z", weights=[1, -1])
    for settings in [dict(symmetry=True), dict(internal_symmetry="off"),
                     dict(wave_storage="sparse")]:
        c = glc.local_product(m, **opts, order=3, algorithm="inverse_response", **settings)
        c.add_static_response(op, gap=True)
        with pytest.raises(ValueError):
            c.run()
    r = inverse(m, opts, op, [.5, .5], 5)
    budget = r["static_calculation"]["largest_dense_workspace_estimate"]
    with pytest.raises((RuntimeError, ValueError), match="max_local_workspace_bytes"):
        inverse(m, opts, op, [.5, .5], 5, limits=dict(max_local_workspace_bytes=budget-1))
    again = inverse(m, opts, op, [.5, .5], 5, limits=dict(max_local_workspace_bytes=budget))
    assert again["series"] == r["series"]
