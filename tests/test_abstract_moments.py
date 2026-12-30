"""Ordered moments on the infinite lattice, exact spatial series and dispatch guards."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import random

import pytest
import glc

GRAPH = "abstract_graphs"
EXACT = pytest.mark.skipif(not glc.has_exact, reason="optional GMP build")
WORKERS = 2 if glc.has_openmp else 1


def diagonal(x, y, z):
    return [[x, 0, 0], [0, y, 0], [0, 0, z]]


def chain(spin=F(1, 2), j=1):
    m = glc.model()
    a = m.add_spin(spin)
    m.add_exchange(a, a, [1], j)
    return m


def decorated(seed, spin, cycle=True):
    rng = random.Random(seed)
    m = glc.model()
    a = m.add_spin(spin, g=diagonal(2, 1, 3))
    b = m.add_spin(spin, [.375], g=[[1, -1, 0], [0, 2, 0], [1, 0, -1]])
    edges = [(a, b, 0), (b, a, 1)]
    if cycle:
        edges.append((a, a, 1))
    for i, j, d in edges:
        m.add_exchange(i, j, [d], diagonal(*(rng.choice([-2, -1, 0, 1, 2]) for _ in range(3))))
    return m


def measure(m, algorithm, arithmetic, order=2, powers=(2, 0, 1), threads=1):
    c = glc.high_temperature(m, order=order, algorithm=algorithm, arithmetic=arithmetic,
                             limits=dict(kernel_cache_bytes=0))
    ops = {"A": glc.spin([1, -1, 1], weights=[1, -1]),
           "B": glc.moment([1, 1, -1], weights=[2, 1])}
    c.add_expectation(ops)
    for a, b in ("AA", "AB", "BB"):
        c.add_susceptibility(a, b, spatial=True)
    c.add_covariances()
    c.add_frequency_moments(ops, powers=powers)
    r = c.run(threads=threads)
    if algorithm == GRAPH:
        assert r["kernel"] == "integer_marked_graph" and r["algorithm"] == GRAPH
        assert r["worker_threads"] == threads
        g = r["abstract_graphs"]
        assert len(g["generated_by_edges"]) == order + max(powers) + 1
        assert g["sector_traces"] and not g["connected_word_traces"]
    return r


def close(a, b):
    assert tuple(map(complex, a)) == pytest.approx(tuple(map(complex, b)), rel=3e-12, abs=5e-12)


def compare(left, right, powers, by_site=True):
    for section in ("static_structure", "spatial_susceptibilities", "thermal_frequency_moments"):
        for k in powers if section == "thermal_frequency_moments" else (None,):
            def rows(r):
                s = r[section]
                data = s["covariance"] if k is None else s["moments"][str(k)]
                return {(x["a"], x["b"], tuple(x["delta"])): [
                    F(y) if isinstance(y, str) else complex(*y) for y in x["coefficients"]]
                    for x in data}
            a, b = rows(left), rows(right)
            # The ordinary route can retain rows with a rounding residual.
            zeros = [0] * (left.order + int(section != "spatial_susceptibilities"))
            for key in a.keys() | b.keys():
                close(a.get(key, zeros), b.get(key, zeros))
    for a, b in product("AB", repeat=2):
        for d in (0, 1, -1):
            close(left.susceptibility_at(a, b, delta=[d]).coefficients,
                  right.susceptibility_at(a, b, delta=[d]).coefficients)
            if by_site:
                close(left.susceptibility_at((a, 1), (b, 0), delta=[d]).coefficients,
                      right.susceptibility_at((a, 1), (b, 0), delta=[d]).coefficients)
        for q in ([0], [.25], [-.271]):
            for method in ("covariance", "susceptibility"):
                close(getattr(left, method)(a, b, momentum=q).coefficients,
                      getattr(right, method)(a, b, momentum=q).coefficients)
            for k in powers:
                close(left.frequency_moment(a, k, b, momentum=q).coefficients,
                      right.frequency_moment(a, k, b, momentum=q).coefficients)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("spin", [F(1, 2), 1])
def test_random_two_site_basis(seed, spin):
    m = decorated(seed, spin, cycle=spin != 1)
    a = measure(m, GRAPH, "floating", threads=WORKERS)
    b = measure(m, "clusters", "floating")
    compare(a, b, range(3))
    if glc.has_exact:
        r = measure(m, GRAPH, "rational")
        compare(r, b, range(3))
        assert isinstance(r, glc.ExactResult)
        for name in ("A", "B"):
            assert r.variance(name).coefficients == r.frequency_moment(name, 0).coefficients
            assert r.frequency_moment(name, 1).coefficients[0] == 0
            assert 2*r.frequency_moment(name, 1).coefficients[1] == r.frequency_moment(name, 2).coefficients[0]


def moments(m, order, powers, *, exact=False, limits=None, threads=1):
    c = glc.high_temperature(m, order=order, algorithm=GRAPH, limits=limits,
                             arithmetic="rational" if exact else "floating")
    c.add_frequency_moments({"Z": glc.spin("z")}, powers=powers)
    return c.run(threads=threads)


@pytest.mark.parametrize("j", [1, diagonal(-1, -1, 0), diagonal(2, 2, -1)])
def test_infinite_temperature_and_conservation(j):
    m = chain(j=j)
    ref = glc.frequency_moments(m, order=6)
    ref.add_observable({"Z": glc.spin("z")})
    inf = ref.run()
    r = moments(m, 2, [6, 0, 1, 2, 3, 4, 5], exact=glc.has_exact)
    for q in ([0], [.13], [.5]):
        coefficients = inf.frequency_moments("Z", momentum=q)
        for k, value in enumerate(coefficients):
            series = r.frequency_moment("Z", k, momentum=q)
            assert series.order == 2
            assert complex(series.coefficients[0]) == pytest.approx(value, abs=5e-12)
            if q == [0] and k:
                assert series.coefficients == (0, 0, 0)


@EXACT
@pytest.mark.parametrize("spin", [F(1, 2), 1])
def test_exact_chain_and_extreme_weights(spin, tmp_path):
    j, w = F(7, 5), F(2**67+3, 2**70+1)
    m = chain(spin, j)
    c = glc.high_temperature(m, order=4, algorithm=GRAPH, arithmetic="rational")
    c.add_observable("A", glc.spin("y", weights=[w]))
    c.add_susceptibility("A", spatial=True)
    c.add_covariances()
    c.add_frequency_moments(dict(A=glc.spin("y", weights=[w])), powers=[0, 1, 2])
    r = c.run()
    path = tmp_path / "ordered.json"
    r.save(path)
    saved = glc.Result.load(path)
    v = spin*(spin+1)*F(1, 3)
    for x in (r, saved):
        assert x.correlation("A", "A")[0] == w*w*v
        assert x.correlation("A", "A", [1])[1] == -j*w*w*v*v
        assert x.susceptibility_at("A", delta=[1]).coefficients[2] == -j*w*w*v*v
        assert x.susceptibility("A").coefficients[1:] == x.variance("A").coefficients[:3]
        # At staggered momentum the spin sum does not commute. Integrate
        # the spectral exponential term by term, retaining the odd moment.
        staggered = [x.frequency_moment("A", k, momentum=[.5]).coefficients for k in range(3)]
        s0, s1, s2 = staggered
        assert x.susceptibility("A", momentum=[.5]).coefficients == (
            0, s0[0], s0[1]-s1[0]/2, s0[2]-s1[1]/2+s2[0]/6)
        assert s1[1] != 0
        assert x.correlation({"A": 1/w}, ("A", 0))[0] == w*v
        assert x.correlation(0, 0, [4])[4] == w*w*j**4*v**5
        for d, row in x.connected_correlations("A", "A").items():
            assert row == x.frequency_moment_at("A", 0, delta=d).coefficients
            assert all(isinstance(y, F) for y in row)
        assert x.frequency_moment_at("A", 2, delta=[12]).coefficients == (0,)*5
        assert x.frequency_moment("A", 2).coefficients == (0,)*5


@EXACT
def test_exact_reductions_and_validation():
    m = decorated(391, F(1, 2))
    r = measure(m, GRAPH, "rational", order=3, threads=WORKERS)
    s = measure(m, GRAPH, "rational", order=3)
    assert s["series"] == r["series"]
    for name in ("spatial_susceptibilities", "thermal_frequency_moments", "static_structure"):
        k = "moments" if name == "thermal_frequency_moments" else "covariance"
        assert s[name][k] == r[name][k]
    for kind in ("fraction", "reverse", "order"):
        cfg = deepcopy(dict(r))
        row = cfg["thermal_frequency_moments"]["moments"]["1"][-1]
        if kind == "fraction":
            row["coefficients"][0] = "2/4"
        elif kind == "reverse":
            row["delta"][0] += 100
        else:
            row["known_order"] -= 1
        with pytest.raises(ValueError):
            glc.ExactResult(cfg)
    with pytest.raises(ValueError):
        r.frequency_moment("A", 4)
    with pytest.raises(ValueError):
        r.correlation({"A": .1}, "B")
    with pytest.raises(ValueError):
        r.susceptibility_at("A", delta=[0, 1])


def test_cache_keys_order_and_resource_limits():
    m = chain(j=diagonal(1, 2, 1))
    first = moments(m, 3, [2])
    other = moments(m, 3, [1, 2])
    hit = moments(m, 3, [2])
    assert hit["kernel_cache"]["hits"] == hit["cluster_count"]
    assert first.frequency_moment("Z", 2).coefficients == other.frequency_moment("Z", 2).coefficients
    assert first.frequency_moment("Z", 2).coefficients == hit.frequency_moment("Z", 2).coefficients
    for limits in (dict(max_states=7), dict(max_clusters=2), dict(max_local_workspace_bytes=12),
                   dict(max_support_workspace_bytes=3)):
        with pytest.raises((ValueError, RuntimeError, OverflowError), match=next(iter(limits))):
            moments(m, 3, [2], limits=limits)
    for spin, power in [(F(1, 2), 15), (1, 11)]:
        with pytest.raises(ValueError, match="order .* power"):
            moments(chain(spin), 2, [power], limits={"thermal_graph_kernel": "integer"})
    with pytest.raises(OverflowError, match="128-bit"):
        moments(chain(j=diagonal(999999, 1, 1)), 2, [6])


@pytest.mark.parametrize("power", [0, 1, 2, 3, 4])
def test_isolated_power_and_prefix(power):
    m = chain(j=diagonal(-1, 2, 3))
    a = moments(m, 2, [power])
    b = moments(m, 3, range(5), threads=WORKERS)
    for d in range(-4, 5):
        assert a.frequency_moment_at("Z", power, delta=[d]).coefficients == (
            b.frequency_moment_at("Z", power, delta=[d]).coefficients[:3])



@EXACT
@pytest.mark.parametrize("n", [2, 5, 10, 14])
@pytest.mark.parametrize("j", [F(2, 3), F(-5, 2)])
def test_dimer_full_combined_order(n, j):
    # Sz at the first site connects the singlet and the m=0 triplet.
    # Both signs of J use the signed gap. Test all the way to N+k=16.
    from math import factorial
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], j)
    powers = list(range(17-n))
    r = moments(m, n, powers, exact=True)
    exp = [j**l / factorial(l) for l in range(n+1)]
    for k in powers:
        row = r.frequency_moment_at(("Z", a), k).coefficients
        for l in range(n+1):
            # Multiply the series by 4*(exp(beta J)+3) before comparing.
            actual = 4*(sum(exp[i]*row[l-i] for i in range(l+1)) + 3*row[l])
            extra = (2*int(k == 0) + (-1)**k) if l == 0 else 0
            assert actual == j**k*(exp[l] + extra)


@pytest.mark.parametrize("spin", [.5, 1])
def test_square_noncommuting_xy(spin):
    cell = glc.unit_cell([1, 0], [0, 1])
    i = cell.add_site([0, 0])
    m = glc.model(cell, spin=spin)
    for d in [[1, 0], [0, 1]]:
        m.add_exchange(i, i, d, diagonal(1, 1, 0))
    results = []
    for alg in ("clusters", GRAPH):
        c = glc.high_temperature(m, order=2, algorithm=alg)
        c.add_frequency_moments({"x": glc.spin("x")}, powers=[1, 2])
        results.append(c.run())
    compare_at = ([.183, -.214], [.5, .5], [0, 0])
    for k in (1, 2):
        for q in compare_at:
            close(*(r.frequency_moment("x", k, momentum=q).coefficients for r in results))


@EXACT
def test_exact_selection_and_rejections():
    m = chain(j=diagonal(1, 2, 0))
    c = glc.high_temperature(m, order=4, arithmetic="rational", algorithm=GRAPH)
    c.add_expectation({"y": glc.spin("y"), "x": glc.spin("x")})
    c.add_susceptibility("y", spatial=True)
    c.add_susceptibility("x")
    r = c.run()
    with pytest.raises(ValueError, match="missing spatial"):
        r.susceptibility_at("x")
    assert r.susceptibility("x").coefficients[1] == F(1, 4)
    c.add_covariances(momenta=[[.16]])
    with pytest.raises(ValueError, match="on the result"):
        c.run()
    for alg in (None, GRAPH):
        d = glc.high_temperature(m, order=4, algorithm=alg, arithmetic="rational")
        if alg is None:
            with pytest.raises(ValueError):
                d.add_frequency_moments({"z": glc.spin("z")}, powers=[1])
        else:
            d.add_frequency_moments({"z": glc.spin([0, 0, .1])}, powers=[1])
            with pytest.raises(ValueError, match="binary float"):
                d.run()


def local_rows(model, probes, n, powers, kernel="products", workers=1, **limits):
    opts = {} if not kernel else dict(algorithm=GRAPH, limits=dict(thermal_graph_kernel=kernel, **limits))
    c = glc.high_temperature(model, order=n, **opts)
    c.add_expectation(probes)
    for a, b in ("AA", "AB", "BB"):
        c.add_susceptibility(a, b, spatial=True)
    c.add_covariances()
    c.add_frequency_moments(probes, powers=powers)
    r = c.run(threads=workers)
    if kernel == "products":
        assert r["kernel"] == "local_product_graph"
        for info in [r["static_calculation"], r["spatial_susceptibilities"],
                     *r["thermal_frequency_moments"]["calculations"].values()]:
            assert info["kernel"] == r["kernel"]
            assert info["max_states"] == 0 and info["finite_solves"] > 0
    return r


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("spin", [.5, 1])
def test_product_real_space_integer_exact(seed, spin):
    model = decorated(seed, spin, cycle=spin != 1)
    probes = {"A": glc.spin([1, -1, 1], weights=[1, -1]),
              "B": glc.moment([1, 1, -1], weights=[2, 1])}
    r = local_rows(model, probes, 2, [2, 0, 1], max_states=1, workers=WORKERS)
    compare(r, measure(model, GRAPH, "floating"), range(3))
    if glc.has_exact:
        compare(r, measure(model, GRAPH, "rational"), range(3))


@pytest.mark.parametrize("kind", ["spin", "matrix", "bond", "reverse", "zero"])
def test_product_real_space_directed_and_mixed(kind, tmp_path):
    model = glc.model(field=[.25, -.1, .3])
    a = model.add_spin(.5, onsite=[[1, .125j], [-.125j, -.1]])
    b = model.add_spin(1, [.375], g=diagonal(1, 2, 3), onsite=diagonal(.25, -.5, .25))
    j = [[.8, .213, .07], [-.22, .7, .18], [.17, .09, .65]]
    t = [list(row) for row in zip(*j)]
    link = model.add_exchange(a, b, [0], 0. if kind == "zero" else j)
    other = model.add_exchange(b, a, [1], t)
    probes = {"A": glc.moment([.3, .1, -.5]), "B": glc.spin("y", weights=[1, -.2])}
    if kind == "matrix":
        probes["B"] = glc.onsite([[[2, .2j], [-.2j, .3]], diagonal(.5, .75, -.5)])
    if kind in ("bond", "reverse", "zero"):
        probes["B"] = glc.bond_operator((other if kind == "reverse" else link).bond, j)
    powers = [0, 1, 2] if kind in ("spin", "matrix") else [0, 1]
    n = 3 if kind == "spin" else 2
    r = local_rows(model, probes, n, powers, workers=WORKERS, max_states=1)
    r.save(tmp_path / "r.json")
    saved = glc.Result.load(tmp_path / "r.json")
    for route in (None, "general", "products"):
        other = local_rows(model, probes, n, powers, kernel=route)
        compare(saved, other, powers, by_site=kind == "spin")
        for name in probes:
            close(r.expectation(name).coefficients, other.expectation(name).coefficients)
        if route == "products":
            for key in ("static_structure", "spatial_susceptibilities"):
                assert r[key]["covariance"] == other[key]["covariance"]
            assert r["thermal_frequency_moments"]["moments"] == other["thermal_frequency_moments"]["moments"]


@pytest.mark.parametrize("spin", [.5, 1, 2, 3.5])
def test_product_field_moment_ladder(spin):
    m = glc.model(field=[0, 0, 1.25])
    m.add_spin(spin)
    r = local_rows(m, {"A": glc.spin("x"), "B": glc.spin("y")}, 6, range(7))
    # [H,Sx]=-i h Sy and [H,Sy]=i h Sx fix both complex phases at every order.
    for k in range(7):
        for a, b in product("AB", repeat=2):
            column = b if k % 2 == 0 else ("B" if b == "A" else "A")
            factor = 1.25**k * (1 if k % 2 == 0 else (-1j if b == "A" else 1j))
            close(r.frequency_moment(a, k, b).coefficients,
                  [factor * z for z in r.covariance(a, column).coefficients])
    assert r.covariance("A", "A").coefficients[0] == pytest.approx(spin*(spin+1)/3)


def test_product_spatial_workspace():
    m = chain(1.5)
    probes = {"A": glc.spin("z"), "B": glc.spin("x")}
    reference = local_rows(m, probes, 3, [0, 2])
    required = max(x["largest_dense_workspace_estimate"] for x in
                   reference["thermal_frequency_moments"]["calculations"].values())
    r = local_rows(m, probes, 3, [0, 2], workers=WORKERS,
                   max_local_workspace_bytes=WORKERS * required)
    assert r["thermal_frequency_moments"]["moments"] == reference["thermal_frequency_moments"]["moments"]
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        local_rows(m, probes, 3, [0, 2], workers=WORKERS,
                   max_local_workspace_bytes=WORKERS * 32768)


@pytest.mark.parametrize("n,k", [(10, 2), (11, 2), (12, 0), (13, 0)])
def test_auto_product_moment_boundary(n, k):
    m = glc.model(field=[0, 0, 1.25])
    m.add_spin(1)

    def solve(**options):
        c = glc.high_temperature(m, order=n, **options)
        c.add_frequency_moments({"x": glc.spin("x")}, powers=[k])
        return c.run(threads=1)

    result = solve(algorithm=GRAPH)
    kernel = "local_product_graph" if n + k <= 12 else "matrix_site_graph"
    assert result["kernel"] == kernel
    close(result.frequency_moment("x", k).coefficients, solve().frequency_moment("x", k).coefficients)


@pytest.mark.parametrize("spins", [(.5, 1), (1, .5)])
def test_product_bond_partial_traces(spins):
    # The full trace is nonzero, and subtracting its scalar leaves
    # nonzero partial traces at both ends of this Hermitian bond.
    m = glc.model(field=[.1, .17, -.2])
    a, b = m.add_spin(spins[0]), m.add_spin(spins[1], [.3])
    link = m.add_exchange(a, b, [0], .57)
    matrix = [[(i + 1) / 4 if i == j else .05*(i + j) for i in range(6)] for j in range(6)]
    powers = [0, 1, 2]

    def solve(kernel):
        c = glc.high_temperature(m, order=3, algorithm=GRAPH, limits={"thermal_graph_kernel": kernel})
        ops = {"A": glc.spin("x"), "B": glc.bond_operator(link.bond, 1.)}
        c.add_expectation(ops)
        c.add_covariances()
        c.add_frequency_moments(ops, powers=powers)
        for x, y in ("AA", "AB", "BB"):
            c.add_susceptibility(x, y, spatial=True)
        req = c.request()
        for items in (req["observables"], req["static_structure"]["probes"],
                      req["thermal_frequency_moments"]["probes"]):
            items[1] = dict(name="B", kind="bond", bond_indices=[0], matrices=[matrix])
        return glc.run(req, threads=1)

    new, old = solve("products"), solve("general")
    compare(new, old, powers, by_site=False)
    close(new.expectation("B").coefficients, old.expectation("B").coefficients)


XY = diagonal(1, 1, 0)
KERNEL = {"integer": "integer_marked_graph", "products": "local_product_graph",
          "general": "matrix_site_graph"}


@pytest.mark.parametrize("s,j,n,k,expected", [
    (.5, XY, 3, 3, "integer"), (1, 1, 3, 3, "integer"), (1, XY, 3, 3, "integer"),
    (1.5, 1, 2, 2, "integer"), (1.5, 1, 2, 3, "products"),
    (1.5, -1, 3, 2, "products"), (1.5, XY, 2, 1, "integer"),
    (1.5, XY, 2, 2, "products"), (1.5, diagonal(2, 2, -1), 3, 1, "products"),
    (2, 1, 2, 1, "integer"), (2, 1, 3, 1, "products"),
    (2, XY, 2, 2, "products"), (2.5, 1, 2, 1, "products"),
    (3, XY, 2, 1, "products"), (2.5, 1, 3, 0, "integer"),
])
def test_dispatch_moment_crossover(s, j, n, k, expected):
    model = chain(s, j)
    powers = [k, 0] if k else [0]
    implicit = moments(model, n, powers)
    automatic = moments(model, n, powers[::-1], threads=WORKERS,
                        limits=dict(thermal_graph_kernel="auto", kernel_cache_bytes=0))
    for r in (implicit, automatic):
        assert r["kernel"] == KERNEL[expected]
        assert r["algorithm"] == GRAPH
    for kernel in ("integer", "products"):
        fixed = moments(model, n, powers, limits=dict(thermal_graph_kernel=kernel))
        assert fixed["kernel"] == KERNEL[kernel]
        for power in powers:
            for q in ([0], [.217], [-.5]):
                ref = fixed.frequency_moment("Z", power, momentum=q).coefficients
                for r in (implicit, automatic):
                    close(r.frequency_moment("Z", power, momentum=q).coefficients, ref)


@pytest.mark.parametrize("n,j,expected", [
    (3, 1, "integer"), (4, 1, "products"), (2, XY, "products"),
])
def test_dispatch_multiple_probes(n, j, expected):
    m = chain(1.5, j)
    probes = {"A": glc.spin([1, -1, 1]), "B": glc.moment("y")}
    r = local_rows(m, probes, n, [0, 2, 1], "auto", workers=WORKERS)
    assert r["kernel"] == KERNEL[expected]
    other = "integer" if expected == "products" else "products"
    compare(r, local_rows(m, probes, n, [0, 1, 2], other), [0, 1, 2], by_site=False)


@pytest.mark.parametrize("offsets,extended", [
    ((0, 0, 0), False), ((2, -1, -1), False), ((0, 0, 1), True), ((2, -1, 0), True),
])
def test_dispatch_translation_cycles(offsets, extended):
    # A shifted basis can make every edge of an isolated triangle cross a cell boundary.
    m = glc.model()
    a, b, c = [m.add_spin(2, [x]) for x in (0, .25, .5)]
    m.add_exchange(a, b, [offsets[0]], 1)
    m.add_exchange(c, b, [-offsets[1]], -1)
    m.add_exchange(c, a, [offsets[2]], 1)
    auto = moments(m, 2, [2])
    assert auto["kernel"] == KERNEL["products" if extended else "integer"]
    other = moments(m, 2, [2], limits=dict(thermal_graph_kernel="integer" if extended else "products"))
    close(auto.frequency_moment("Z", 2, momentum=[.23]).coefficients,
          other.frequency_moment("Z", 2, momentum=[.23]).coefficients)


@pytest.mark.parametrize("j,expected", [(0, "integer"), (1, "products")])
def test_dispatch_disconnected_shifted_dimer(j, expected):
    m = glc.model()
    a, b, c = [m.add_spin(2, [x]) for x in (0, .25, .5)]
    m.add_exchange(a, b, [-1], 1)
    m.add_exchange(c, c, [1], j)
    assert moments(m, 2, [2])["kernel"] == KERNEL[expected]


def test_dispatch_exclusions_and_guards():
    m = chain(1.5, XY)
    c = glc.high_temperature(m, order=3, algorithm=GRAPH)
    ops = {"Z": glc.spin("z")}
    c.add_static_structure_factor(ops)
    assert c.run(threads=1)["kernel"] == KERNEL["integer"]
    c.add_frequency_moments(ops, powers=[1])
    assert c.run(threads=1)["kernel"] == KERNEL["products"]
    c.add_quantum_fisher_information(ops)
    assert c.run(threads=1)["kernel"] == KERNEL["integer"]
    assert moments(m, 2, [2], limits=dict(max_states=1))["kernel"] == KERNEL["products"]
    with pytest.raises((RuntimeError, ValueError), match="max_states"):
        moments(m, 2, [2], limits=dict(thermal_graph_kernel="integer", max_states=1))
    with pytest.raises((RuntimeError, ValueError), match="max_local_workspace_bytes"):
        moments(m, 2, [2], limits=dict(max_local_workspace_bytes=1))
    with pytest.raises(ValueError, match="order .* power"):
        moments(m, 2, [11], limits={"thermal_graph_kernel": "integer"})


@EXACT
def test_dispatch_exact_and_general():
    m = chain(2, XY)
    r, exact = moments(m, 2, [2]), moments(m, 2, [2], exact=True)
    assert r["kernel"] == KERNEL["products"] and exact["kernel"] == KERNEL["integer"]
    close(r.frequency_moment("Z", 2, momentum=[.257]).coefficients,
          exact.frequency_moment("Z", 2, momentum=[.257]).coefficients)
    m = glc.model()
    a, b = m.add_spin(1.5), m.add_spin(1.5, [.25])
    m.add_exchange(a, b, [0], XY)
    matrix = moments(m, 2, [2], limits=dict(thermal_graph_kernel="general"))
    assert matrix["kernel"] == KERNEL["general"]
    close(matrix.frequency_moment("Z", 2, momentum=[.31]).coefficients,
          moments(m, 2, [2]).frequency_moment("Z", 2, momentum=[.31]).coefficients)


@pytest.mark.parametrize("extra", ["cumulants", "bond", "cache"])
def test_dispatch_combined_observables_and_cache(extra):
    m = glc.model()
    a = m.add_spin(1.5)
    link = m.add_exchange(a, a, [1], XY)
    c = glc.high_temperature(m, order=2, algorithm=GRAPH)
    c.add_frequency_moments({"Z": glc.spin("z")}, powers=[2])
    if extra == "cumulants":
        c.add_cumulants({"M": glc.spin("z")}, orders=[2])
    if extra == "bond":
        c.add_expectation("B", glc.bond_operator(link.bond, 1))
    opts = {"thermal_graph_kernel": "integer"}
    moments(m, 2, [2], limits=opts)
    saved = moments(m, 2, [2], limits=opts)
    assert saved["kernel_cache"]["hits"] > 0
    r = c.run(threads=1)
    assert r["kernel"] == KERNEL["products" if extra == "cache" else "integer"]
    close(r.frequency_moment("Z", 2, momentum=[.3]).coefficients,
          saved.frequency_moment("Z", 2, momentum=[.3]).coefficients)


@pytest.mark.parametrize("seed", [12, 152, 29])
def test_dispatch_coloured_exchange(seed):
    model = decorated(seed, 1.5)
    probes = {"A": glc.spin([1, -1, 1], weights=[1, -1]),
              "B": glc.moment([1, 1, -1], weights=[2, 1])}
    r = local_rows(model, probes, 2, [2, 0, 1], "auto", workers=WORKERS)
    assert r["kernel"] == KERNEL["products"]
    compare(r, local_rows(model, probes, 2, [2, 0, 1], "integer"), range(3))
    if glc.has_exact:
        compare(r, measure(model, GRAPH, "rational"), range(3))
