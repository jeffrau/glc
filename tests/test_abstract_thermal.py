"""Public, coefficient-wise backends, identical physical conventions."""
import math
from fractions import Fraction as F

import pytest
import glc

GRAPH = "abstract_graphs"
THREADS = 2 if glc.has_openmp else 1
EXACT = pytest.mark.skipif(not glc.has_exact, reason="optional GMP build")


def diag(x, y, z):
    return [[x, 0, 0], [0, y, 0], [0, 0, z]]


def lattice(name, spin=.5, exchange=1):
    c = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
    a = c.add_site([0, 0, 0])
    m = glc.model(c, spin=spin)
    steps = [(1, 0, 0)]
    if name != "chain":
        steps.append((0, 1, 0))
    if name == "triangle":
        steps.append((1, -1, 0))
    if name in ("sc", "bcc", "fcc"):
        steps.append((0, 0, 1))
    if name == "bcc":
        steps.append((1, 1, 1))
    if name == "fcc":
        steps.extend([(1, -1, 0), (1, 0, -1), (0, 1, -1)])
    for d in steps:
        m.add_exchange(a, a, d, exchange)
    return m


def same(left, right):
    assert len(left) == len(right)
    assert left == pytest.approx(right, abs=2e-12, rel=3e-11)


def marked(m, algorithm, order, *, threads=1, symmetry=False):
    c = glc.high_temperature(m, order=order, algorithm=algorithm, symmetry=symmetry,
                             limits={"kernel_cache_bytes": 0})
    c.add_expectation({"a": glc.spin([1, -.5, .25]), "b": glc.moment([0, .5, 1])})
    for a, b in ("aa", "ab", "bb"):
        c.add_susceptibility(a, b, spatial=True)
    c.add_covariances(momenta=[[0], [.17, -.28, .21]])
    r = c.run(threads=threads)
    if algorithm == GRAPH:
        assert r["algorithm"] == GRAPH and r["kernel"] == "integer_marked_graph"
        assert r["finite_traces"] > 0 and not r["kernel_cache"]["hits"]
        assert r["worker_threads"] == threads
    else:
        assert r["backend"] == "high_temperature" and "kernel_batching" in r
    return r


@pytest.mark.parametrize("spin", [.5, 1])
@pytest.mark.parametrize("model", ["chain", "square", "triangle", "sc", "bcc", "fcc"])
def test_displacements(spin, model):
    m = lattice(model, spin)
    n = 4 if model in ("chain", "square", "triangle") else 3
    a, b = [marked(m, alg, n) for alg in (GRAPH, "clusters")]
    assert a["abstract_graphs"]["bipartite"] == (model not in ("triangle", "fcc"))
    for key, series in a["series"].items():
        same(series["coefficients"], b["series"][key]["coefficients"])
    for section in ("static_structure", "spatial_susceptibilities"):
        def rows(r):
            return {(v["a"], v["b"], tuple(v["delta"])): [complex(*x) for x in v["coefficients"]]
                    for v in r[section]["covariance"]}
        x, y = rows(a), rows(b)
        zeros = [0j]*(n+int(section == "static_structure"))
        for key in x.keys() | y.keys():
            same(x.get(key, zeros), y.get(key, zeros))
    for i, j in ("aa", "ab", "ba", "bb"):
        same(a.susceptibility(i, j).coefficients[1:], a.covariance(i, j).coefficients[:n-1])
        for r in (a, b):
            assert r.susceptibility(i, j).order == n-1 and r.covariance(i, j).order == n
        for q in ([.171, .259, -.197], [.5, .5, .5]):
            for fn in ("susceptibility", "covariance"):
                same(getattr(a, fn)(i, j, momentum=q).coefficients,
                     getattr(b, fn)(i, j, momentum=q).coefficients)


@pytest.mark.parametrize("spin", [.5, 1])
@pytest.mark.parametrize("exchange,passes", [(diag(1, 1, 0), 2), (diag(-1, -1, .5), 2),
                                             (diag(-.5, .25, 1), 3)])
def test_nonconserving_axes(spin, exchange, passes):
    m = lattice("chain", spin, exchange)
    a = marked(m, GRAPH, 5, threads=THREADS, symmetry=True)
    b = marked(m, "clusters", 5)
    assert len(a["abstract_graphs"]["axis_passes"]) == passes
    for i, j in ("aa", "ab", "ba", "bb"):
        for q in ([0], [.317]):
            for fn in ("susceptibility", "covariance"):
                same(getattr(a, fn)(i, j, momentum=q).coefficients,
                     getattr(b, fn)(i, j, momentum=q).coefficients)
    for key, series in a["series"].items():
        same(series["coefficients"], b["series"][key]["coefficients"])


def test_bilayer_odd_and_basis_relabelling():
    def run(alg, reverse, workers):
        m = glc.model(glc.unit_cell([1, 0], [0, 1]))
        a, b = [m.add_spin(.5, [.23*j, .17*j], g=1+j) for j in ([1, 0] if reverse else [0, 1])]
        if reverse:
            b, a = a, b
        for t in (a, b):
            for d in [[0, 1], [1, 0]]:
                m.add_exchange(t, t, d, 1)
        m.add_exchange(b, a, [0, 0], 2.5)
        c = glc.high_temperature(m, order=4, algorithm=alg, limits={"kernel_cache_bytes": 0})
        c.add_expectation({"a": glc.spin("z", site=a), "b": glc.moment("z", site=b),
                           "odd": glc.spin("z", weights=[-1, 1] if reverse else [1, -1])})
        c.add_susceptibility("a", "b", spatial=True)
        c.add_susceptibility("odd", spatial=True)
        c.add_covariances()
        return c.run(threads=workers)

    ref = run("clusters", False, 1)
    for reverse, workers in [(False, THREADS), (True, 1)]:
        r = run(GRAPH, reverse, workers)
        for q in ([.5, .5], [.121, -.273]):
            for f in ("covariance", "susceptibility"):
                left, right = getattr(r, f), getattr(ref, f)
                for a, b in [("odd", "odd"), ("a", "b"), ("b", "a")]:
                    same(left(a, b, momentum=q).coefficients, right(a, b, momentum=q).coefficients)
                assert abs(left("a", "b", momentum=q).coefficients[-1].imag) > 1e-9


@EXACT
@pytest.mark.parametrize("name", ["chain", "triangle", "square", "bcc", "sc", "fcc"])
@pytest.mark.parametrize("j", [1, diag(1, 1, 0)])
def test_exact_derivatives(name, j):
    m = lattice(name, exchange=j)
    answers = []
    for alg, mode in ((None, "rational"), (GRAPH, "rational"), (GRAPH, "floating")):
        c = glc.high_temperature(m, order=5, field_order=4, algorithm=alg, arithmetic=mode)
        c.add_observable("z", glc.spin("z"))
        answers.append(c.run(threads=THREADS))
    ordinary, exact, real = answers
    assert ordinary["algorithm"] == "terms" and exact["algorithm"] == GRAPH
    assert ordinary["series"] == exact["series"]
    for key, series in exact["series"].items():
        expected = [float(F(x)) for x in series["coefficients"]]
        if "log_offset" in series:
            expected[0] = math.log(2)
        same(real["series"][key]["coefficients"], expected)


@EXACT
def test_fcc_integer_and_cache():
    def run(name, scale=1, cache=1 << 24):
        return glc.high_temperature(lattice(name, exchange=scale), order=10, algorithm=GRAPH,
                                    arithmetic="rational", limits={"kernel_cache_bytes":cache}).run()
    run("square", cache=0)
    run("sc")
    result = run("fcc")
    assert result["kernel_cache"]["hits"] > 0
    assert F(result["series"]["log_partition_per_site"]["coefficients"][10])*4**10*math.factorial(10) == 750412309248
    assert result["series"] == run("fcc", cache=0)["series"]
    scaled = run("fcc", F(1, 3))
    for k, (x, y) in enumerate(zip(result.energy.coefficients, scaled.energy.coefficients)):
        assert x == y*3**(k+1)


def test_word_path_and_prefix():
    # An order-eight spin-one chain reaches nine vertices. On the longest
    # path each edge occurs once. Its two endpoints factorize at beta=0.
    m = lattice("chain", 1)
    c = glc.high_temperature(m, order=8, algorithm=GRAPH, limits={"kernel_cache_bytes":0})
    c.add_static_structure_factor({"z": glc.spin("z")})
    r = c.run()
    assert r["abstract_graphs"]["connected_word_traces"] > 0
    assert r.connected_correlation(0, 0, [8])[-1] == pytest.approx((2/3)**9)
    c = glc.high_temperature(m, order=10, algorithm=GRAPH, limits={"kernel_cache_bytes":0})
    c.add_expectation("z", glc.spin("z"))
    c.add_susceptibility("z", spatial=True)
    t = c.run()
    assert t["abstract_graphs"]["connected_word_traces"] > 0
    same(t.susceptibility("z").coefficients[1:], r.variance("z").coefficients)


@pytest.mark.parametrize("limit", ["max_clusters", "max_states", "max_local_workspace_bytes",
                                   "max_support_workspace_bytes"])
def test_guards_even_after_cache(limit):
    m = lattice("chain")
    glc.high_temperature(m, order=5, algorithm=GRAPH).run()
    with pytest.raises((RuntimeError, ValueError, OverflowError), match=limit):
        glc.high_temperature(m, order=5, algorithm=GRAPH, limits={limit: 1}).run()


@pytest.mark.parametrize("case", ["mixed", "off_diagonal", "field", "onsite", "large_spin", "scale",
                                  "bond_probe", "frequency", "cumulant", "nonconserved", "local", "quad"])
def test_refuse_incompatible_requests(case):
    m = glc.model(field=[0, 0, 1e-22] if case=="field" else None)
    a = m.add_spin(1.5 if case=="large_spin" else .5, onsite=[[0,0],[0,1]] if case=="onsite" else None)
    b = m.add_spin(1 if case=="mixed" else .5)
    j = diag(1, 1, 0)
    if case=="off_diagonal":
        j[0][1] = 1e-22
    link = m.add_exchange(a, b, [0], j)
    if case=="scale":
        m.add_exchange(a, a, [1], 1e-10)
    with pytest.raises((ValueError, RuntimeError), match="abstract_graphs"):
        c = glc.high_temperature(m, order=4, algorithm=GRAPH, field_order=4 if case=="nonconserved" else 2,
                                 limits={"thermal_graph_kernel": "integer"},
                                 arithmetic="quad" if case=="quad" else None,
                                 backend="local" if case=="local" else None)
        if case=="nonconserved":
            c.add_observable("x", glc.spin("x"))
        if case=="bond_probe":
            c.add_observable("j", glc.bond_operator(link.bond, 1))
        if case=="frequency":
            c.add_frequency_moments({"x": glc.spin("x")}, powers=[13])
        if case=="cumulant":
            c.add_cumulants({"x": glc.spin("x")}, orders=[2])
        c.run()



def test_xy_chain_free_fermions_and_independent_axes():
    # Half-filled hopping chain. For epsilon=cos(k) the band moments
    # are binomial(2j,j)/4^j. Derive tanh(x) from y'=1-y^2.
    m = lattice("chain", exchange=diag(1,1,0))
    c = glc.high_temperature(m, order=12, algorithm=GRAPH)
    c.add_expectation({"x": glc.spin("x"), "z": glc.spin("z")})
    c.add_susceptibility("x", spatial=True)
    c.add_susceptibility("z", spatial=True)
    c.add_covariances()
    r = c.run(threads=THREADS)
    a = [F(0)]
    for n in range(12):
        a.append((F(n == 0) - sum(a[k]*a[n-k] for k in range(n+1)))/(n+1))
    energy = [0. if n%2 == 0 else -float(a[n])*math.comb(n+1,(n+1)//2)/4**(n+1)
              for n in range(12)]
    same(r.energy.coefficients, energy)
    same(r.susceptibility("z").coefficients[1:], r.variance("z").coefficients[:11])
    assert abs(r.susceptibility("x").coefficients[3] - r.variance("x").coefficients[2]) > .001
    assert r["abstract_graphs"]["connected_word_traces"] > 0


def test_spin_one_xy_local_sum_rule():
    m = lattice("chain", 1, diag(1,1,0))
    c = glc.high_temperature(m, order=8, algorithm=GRAPH, limits={"kernel_cache_bytes": 0})
    c.add_static_structure_factor({axis: glc.spin(axis) for axis in "xyz"})
    r = c.run()
    rows = [r.connected_correlation(i, i, [0]) for i in range(3)]
    assert abs(rows[2][2]) > .01
    same([sum(x) for x in zip(*rows)], [2] + [0]*8)
    same(rows[0], rows[1])


def test_spin_rotation_and_derived_readers():
    m = lattice("square", .5, diag(1,1,0))
    q = [.23,-.07,0.]
    def read(alg, workers):
        c = glc.high_temperature(m, order=4, algorithm=alg, limits={"kernel_cache_bytes":0})
        c.add_static_structure_factor(glc.cartesian_moments(prefix=""), momenta=[q])
        return c.run(threads=workers)
    ref, test = read("clusters", 1), read(GRAPH, THREADS)
    assert test["static_structure"] == read(GRAPH, 1)["static_structure"]
    same(ref.neutron_intensity(q).coefficients, test.neutron_intensity(q).coefficients)
    def length(r):
        return r.correlation_length_squared("x", momentum=q, direction=[1,.1,0]).coefficients
    same(length(test), length(ref))
    other = lattice("square", .5, diag(0,1,1))
    c = glc.high_temperature(other, order=4, algorithm=GRAPH)
    c.add_static_structure_factor({"x": glc.spin("x")})
    same(c.run().variance("x",momentum=q).coefficients, test.variance("z",momentum=q).coefficients)


def test_checked_integer_bounds_and_no_fallback():
    m = lattice("chain", .5, diag(1,1,10**6))
    with pytest.raises((OverflowError,RuntimeError),match="128-bit"):
        glc.high_temperature(m, order=8, algorithm=GRAPH).run()
    with pytest.raises(ValueError,match="order"):
        glc.high_temperature(m, order=17, algorithm=GRAPH,
                             limits={"thermal_graph_kernel": "integer"}).run()
    assert "kernel_batching" in glc.high_temperature(m, order=2).run()


@pytest.mark.parametrize("spin", [.5, 1])
@pytest.mark.parametrize("exchange", [diag(1, 1, 0), diag(1, -.5, .25)])
@pytest.mark.parametrize("measure", ["S", "K", "K_with_z_covariance"])
def test_independent_probe_selections(spin, exchange, measure):
    # A spatial-only request leaves the uniform pair list empty. Each
    # measurement must supply its own axes, even when another is present.
    m = lattice("square", spin, exchange)
    results = []
    for alg in (GRAPH, "clusters"):
        c = glc.high_temperature(m, order=5, algorithm=alg)
        probes = {"x": glc.spin("x"), "y": glc.spin("y")}
        if measure == "S":
            c.add_static_structure_factor(probes)
        else:
            c.add_expectation(probes)
            for axis in probes:
                c.add_susceptibility(axis, spatial=True)
            if measure == "K_with_z_covariance":
                c.add_static_structure_factor({"z": glc.spin("z")})
        results.append(c.run(threads=THREADS))
    a, b = results
    assert a["algorithm"] == GRAPH and "kernel_batching" in b
    for q in ([0], [.137, .293, 0]):
        for axis in probes:
            method = "variance" if measure == "S" else "susceptibility"
            same(getattr(a, method)(axis, momentum=q).coefficients,
                 getattr(b, method)(axis, momentum=q).coefficients)
        if measure == "K_with_z_covariance":
            same(a.variance("z", momentum=q).coefficients, b.variance("z", momentum=q).coefficients)


@pytest.mark.parametrize("spin", [1.5, 2, 2.5])
@pytest.mark.parametrize("xy", [False, True])
def test_higher_spin_uniform_words(spin, xy):
    m = lattice("square", spin, diag(1, 1, 0) if xy else 1)

    def solve(alg, workers):
        c = glc.high_temperature(m, order=6, algorithm=alg, limits={"kernel_cache_bytes": 0})
        c.add_observable("z", glc.spin("z"))
        return c.run(threads=workers)

    plain, graph = solve("clusters", 1), solve(GRAPH, THREADS)
    assert graph["kernel"] == "integer_marked_graph"
    counts = graph["abstract_graphs"]
    assert counts["connected_word_traces"] > 0 and counts["sector_traces"] > 0
    assert graph["series"] == solve(GRAPH, 1)["series"]
    for name, s in plain["series"].items():
        same(s["coefficients"], graph["series"][name]["coefficients"])


@pytest.mark.parametrize("spin", [1.5, 2])
def test_higher_spin_xyz(spin):
    # Periodic in the lattice direction, including a nonconserved axis
    # and a nonconstant coincident equal-time correlator.
    m = lattice("chain", spin, diag(1, -2, 3))
    graph, plain = (marked(m, alg, 3) for alg in (GRAPH, "clusters"))
    for a, b in ("aa", "ab", "bb"):
        for q in ([0], [.243]):
            for f in ("susceptibility", "covariance"):
                same(getattr(graph, f)(a, b, momentum=q).coefficients,
                     getattr(plain, f)(a, b, momentum=q).coefficients)


@pytest.mark.parametrize("feature", ["field", "onsite", "dm", "mixed", "forced"])
def test_matrix_site_graph(feature):
    m = glc.model(field=[.07, -.2, .5] if feature == "field" else None)
    a = m.add_spin(.5, onsite=[[.4, .1j], [-.1j, -.3]] if feature == "onsite" else None)
    b = m.add_spin(1 if feature == "mixed" else .5, [.37], g=1.5)
    d = .28 if feature == "dm" else 0.
    j = [[.35, d, 0], [-d, .25, d], [0, 0, -.21]]
    m.add_exchange(a, b, [0], j)
    m.add_exchange(b, a, [1], j)
    m.add_exchange(a, a, [1], -.15)

    def solve(kernel, threads):
        options = {} if not kernel else dict(algorithm=GRAPH, limits={"thermal_graph_kernel": kernel})
        c = glc.high_temperature(m, order=3, **options)
        probes = {"a": glc.spin([.1, -.4, 1], weights=[1, -.5]), "b": glc.moment("y")}
        c.add_expectation(probes)
        for u, v in ("aa", "ab", "bb"):
            c.add_susceptibility(u, v, spatial=True)
        c.add_covariances()
        c.add_frequency_moments(probes, powers=[1])
        c.add_quantum_fisher_information(probes)
        return c.run(threads=threads)

    ref = solve(None, 1)
    graph = solve("general" if feature == "forced" else "auto", THREADS)
    assert graph["kernel"] == "matrix_site_graph" and graph["algorithm"] == GRAPH
    assert graph["abstract_graphs"]["topologies"] == graph["finite_traces"] > 0
    assert graph["abstract_graphs"]["subtractions"] > 0
    for key, series in ref["series"].items():
        same(graph["series"][key]["coefficients"], series["coefficients"])
    for a, b in ("aa", "ab", "ba", "bb"):
        for q in ([0], [.217], [-.217]):
            for name in ("susceptibility", "covariance", "qfi", "frequency_moment"):
                args = (a, 1, b) if name == "frequency_moment" else (a, b)
                same(getattr(graph, name)(*args, momentum=q).coefficients,
                     getattr(ref, name)(*args, momentum=q).coefficients)
    if feature == "dm":
        other = solve("general", 1)
        for section in ("series", "static_structure", "thermal_frequency_moments",
                        "spatial_susceptibilities", "quantum_fisher_information"):
            assert other[section].get("covariance", other[section].get("moments", other[section])) == \
                graph[section].get("covariance", graph[section].get("moments", graph[section]))


def test_general_bond_pairs_and_higher_derivatives():
    m = glc.model(field=[.3, 0, -.4])
    a = m.add_spin(.5)
    link = m.add_exchange(a, a, [1], diag(.7, -.23, .11))
    probe = glc.bond_operator(link.bond, [[0, 0, .4], [-.1, .5, 0], [0, 0, 1]])
    for degree in (2, 4):
        results = []
        for alg in (GRAPH, "clusters"):
            c = glc.high_temperature(m, order=4, algorithm=alg, field_order=degree)
            c.add_observable("B", probe)
            if degree == 2:
                c.add_observable("x", glc.spin("x"))
                c.add_susceptibility("B", "x", spatial=True)
                c.add_covariances()
            results.append(c.run(threads=1))
        graph, ref = results
        assert graph["kernel"] == "matrix_site_graph"
        for key, series in ref["series"].items():
            same(graph["series"][key]["coefficients"], series["coefficients"])
        if degree == 2:
            for f in ("covariance", "susceptibility"):
                same(getattr(graph, f)("B", "x", momentum=[.237]).coefficients,
                     getattr(ref, f)("B", "x", momentum=[.237]).coefficients)


@pytest.mark.parametrize("limit", ["max_states", "max_clusters", "max_local_workspace_bytes",
                                    "max_support_workspace_bytes", "thermal_graph_kernel"])
def test_general_graph_guards(limit):
    m = lattice("chain")
    limits = {"thermal_graph_kernel": "general", limit: 1}
    with pytest.raises((RuntimeError, ValueError, OverflowError), match=limit):
        glc.high_temperature(m, order=4, algorithm=GRAPH, limits=limits).run()
    with pytest.raises(ValueError, match="thermal_graph_kernel"):
        glc.high_temperature(m, order=4, limits={"thermal_graph_kernel": "general"}).run()


@EXACT
@pytest.mark.parametrize("twice", [3, 4, 5, 7, 10])
def test_exact_higher_spin_dimer_multiplets(twice):
    # Total spin L occurs once at every L=0,...,2S. The two numerators
    # are the energy and the conserved total magnetization squared.
    spin = F(twice, 2)
    m = glc.model()
    a, b = m.add_spin(spin), m.add_spin(spin, [.31])
    m.add_exchange(a, b, [0], 1)
    n = 10
    c = glc.high_temperature(m, order=n, algorithm=GRAPH, arithmetic="rational")
    c.add_observable("z", glc.spin("z"))
    r = c.run(threads=1)
    assert r["kernel"] == "integer_marked_graph"
    z, e, m2 = [[F(0)] * n for _ in range(3)]
    for ell in range(twice + 1):
        energy = F(ell * (ell + 1), 2) - spin * (spin + 1)
        weight = F(2*ell + 1)
        for k in range(n):
            z[k] += weight
            e[k] += weight * energy
            m2[k] += weight * F(ell*(ell+1), 3)
            weight *= -energy / (k+1)
    for row in (e, m2):
        for k in range(n):
            row[k] = (row[k] - sum(z[i] * row[k-i] for i in range(1, k+1))) / z[0]
    assert list(r.energy.coefficients) == [x/2 for x in e]
    assert list(r.susceptibility("z").coefficients) == [0] + [x/2 for x in m2[:-1]]


@EXACT
@pytest.mark.parametrize("spin", [F(3, 2), 2])
def test_exact_higher_spin_longest_paths(spin):
    m = lattice("chain", spin)
    c = glc.high_temperature(m, order=6, algorithm=GRAPH, arithmetic="rational")
    c.add_static_structure_factor({"z": glc.spin("z")})
    r = c.run(threads=1)
    assert r["abstract_graphs"]["connected_word_traces"] > 0
    for n in range(1, 7):
        corr = r.connected_correlation(0, 0, [n])
        assert list(corr[:n]) == [0] * n
        assert corr[n] == (-1)**n * (F(spin*(spin+1), 3))**(n+1)


def product_calculation(m, n, **limits):
    return glc.high_temperature(m, order=n, algorithm=GRAPH,
                                limits=dict(thermal_graph_kernel="products", **limits))


def check_products(result, reference):
    assert result["kernel"] == "local_product_graph"
    stats = result["abstract_graphs"]
    assert stats["connected_multisets"] > 0 and stats["trace_orderings"] > 0
    assert stats["largest_product_dimension"] == stats["subtractions"] == 0
    assert result["series"].keys() == reference["series"].keys()
    for key, row in result["series"].items():
        same(row["coefficients"], reference["series"][key]["coefficients"])


@pytest.mark.parametrize("spin", [.5, 1, 1.5, 2])
def test_local_products_integer_overlap(spin):
    # Different orders of three spin matrices can differ by a sign.
    # Keep the two ends of each bond paired, including repeated copies.
    m = lattice("triangle", spin, diag(-.5, .75, .25))
    n = 6
    def solve(kernel):
        c = glc.high_temperature(m, order=n, algorithm=GRAPH,
                                 limits={"thermal_graph_kernel": kernel})
        c.add_observable("x", glc.spin([.5, -.1, .6]))
        return c.run(threads=THREADS)
    r = solve("integer")
    assert r["kernel"] == "integer_marked_graph"
    check_products(solve("products"), r)


@pytest.mark.parametrize("geometry", ["square", "ferri", "isolated"])
def test_local_products_general_overlap(geometry):
    # Use a generic field, a nonsymmetric exchange with independent ratios,
    # and complex Hermitian onsite matrices on inequivalent sites.
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[-.4, .17, .33])
    a = m.add_spin(.5, onsite=[[1, -.25j], [.25j, -.7]])
    j = [[math.sqrt(2)/3, .1, -.2], [-.1, -.13, .27], [.09, -.05, .21]]
    weights = [1]
    ops = [[[.25, .3j], [-.3j, .75]]]
    if geometry == "ferri":
        b = m.add_spin(1, [.25, .3], g=1.7, onsite=diag(.7, .1, .7))
        m.add_exchange(a, b, [0, 0], j)
        m.add_exchange(b, a, [1, 0], j)
        m.add_exchange(a, a, [1, 0], -.25)
        weights.append(-.2)
        ops.append(diag(1, .5, 1))
    elif geometry == "square":
        m.add_exchange(a, a, [1, 0], j)
        m.add_exchange(a, a, [0, 1], list(map(list, zip(*j))))

    def solve(kernel, threads):
        options = ({"algorithm": GRAPH, "limits": {"thermal_graph_kernel": kernel}}
                   if kernel else {})
        c = glc.high_temperature(m, order=5, **options)
        c.add_expectation({"P": glc.onsite(ops), "X": glc.spin("x", weights=weights),
                           "M": glc.moment([.3, -.8, .5])})
        for u, v in ("MM", "PX", "MX"):
            c.add_susceptibility(u, v)
        return c.run(threads=threads)
    r = solve("products", 1)
    check_products(r, solve("general", 1))
    check_products(r, solve(None, 1))
    assert r["series"] == solve("products", THREADS)["series"]


def test_local_products_spin_rotation_and_offsets():
    # A cyclic permutation of spin axes preserves the entire source problem.
    j = [[.5, .25, .4], [-.25, math.pi/6, 0], [0, 0, -.23]]
    def solve(rotation, shift):
        f = [.23, -.27, .1]
        m = glc.model(field=[f[i] for i in rotation])
        a = m.add_spin(.5, onsite=[[shift, 0], [0, shift]])
        m.add_exchange(a, a, [1], [[j[i][k] for k in rotation] for i in rotation])
        c = product_calculation(m, 6, max_states=1)
        c.add_observable("a", glc.spin([int(i == 0) for i in rotation]))
        return c.run(threads=1)
    r = solve([0, 1, 2], 0)
    check_products(r, solve([1, 2, 0], 0))
    shifted = solve([0, 1, 2], 2.)
    same([r.energy.coefficients[0]+2, *r.energy.coefficients[1:]], shifted.energy.coefficients)
    same(r.susceptibility("a").coefficients, shifted.susceptibility("a").coefficients)


@pytest.mark.parametrize("request_type", ["qfi", "order", "workspace", "clusters", "support",
                                          "moment_order"])
def test_local_products_refusal(request_type):
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1.)
    limits = {"workspace": "max_local_workspace_bytes", "clusters": "max_clusters",
              "support": "max_support_workspace_bytes"}
    opts = {limits[request_type]: 1} if request_type in limits else {}
    c = product_calculation(m, 13 if request_type == "order" else 4, **opts)
    probes = {"x": glc.spin("x")}
    if request_type == "moment_order":
        c.add_frequency_moments(probes, powers=[9])
    elif request_type == "qfi":
        c.add_quantum_fisher_information(probes)
    with pytest.raises((ValueError, RuntimeError), match=limits.get(request_type, "products")):
        c.run(threads=1)


@pytest.mark.parametrize("spins,extra,kernel", [
    ((1, 1), None, "local_product_graph"),
    ((.5, 1.5), None, "local_product_graph"),
    ((.5, .5), None, "matrix_site_graph"),
    ((1, 1), "bond", "matrix_site_graph"),
    ((1, 1), "spatial", "local_product_graph"),
    ((1, 1), "static", "local_product_graph"),
    ((1, 1), "moments", "local_product_graph"),
    ((1, 1), "qfi", "matrix_site_graph"),
    ((1, 1), "integer", "integer_marked_graph"),
])
def test_automatic_thermal_kernel(spins, extra, kernel):
    # The matrix basis grows as a product of 2S+1. The default leaves it
    # for spin one half, bond sources and Fisher measurements.
    m = glc.model(field=None if extra == "integer" else [.2, 0, .4])
    a, b = m.add_spin(spins[0]), m.add_spin(spins[1], [.5])
    bond = m.add_exchange(a, b, [0], .7)
    m.add_exchange(b, a, [1], .7)

    def solve(**options):
        c = glc.high_temperature(m, order=3, **options)
        probes = {"z": glc.spin("z")}
        if extra == "static":
            c.add_static_structure_factor(probes)
        elif extra == "moments":
            c.add_frequency_moments(probes, powers=[1])
        elif extra == "qfi":
            c.add_quantum_fisher_information(probes)
        else:
            c.add_observable("z", glc.bond_operator(bond.bond, 1.) if extra == "bond" else glc.spin("z"))
            if extra == "spatial":
                c.add_susceptibility("z", spatial=True)
        return c.run(threads=1)

    r, ref = solve(algorithm=GRAPH), solve()
    assert r["kernel"] == kernel
    for key, row in ref["series"].items():
        same(r["series"][key]["coefficients"], row["coefficients"])


@pytest.mark.parametrize("spins,shift,order,limits,kernel", [
    ((1, 1), 0, 4, {}, "matrix_site_graph"),
    ((1, 1), 1, 4, {}, "matrix_site_graph"),
    ((1, 1), 0, 12, {}, "matrix_site_graph"),
    ((1, .5, 2), 0, 4, {}, "matrix_site_graph"),
    ((1,) * 6, 0, 4, {}, "matrix_site_graph"),
    ((1,) * 7, 0, 4, {}, "local_product_graph"),
    ((1,), 0, 4, {}, "local_product_graph"),
    ((1, 1), 0, 4, {"max_states": 8}, "local_product_graph"),
    ((1,) * 6, 0, 4, {"max_local_workspace_bytes": 2**22}, "local_product_graph"),
])
def test_automatic_kernel_on_finite_systems(spins, shift, order, limits, kernel):
    # A fixed small basis beats the growing number of product orderings.
    # At low order the limits must not turn that preference into a refusal.
    m = glc.model(field=[.2, 0, .4])
    sites = [m.add_spin(s, [i/8]) for i, s in enumerate(spins)]
    for a, b in zip(sites, sites[1:]):
        m.add_exchange(a, b, [shift], .7)

    def solve(**options):
        c = glc.high_temperature(m, order=order, **options)
        c.add_observable("z", glc.spin("z"))
        return c.run(threads=1)

    r, ref = solve(algorithm=GRAPH, limits=limits), solve()
    assert r["kernel"] == kernel
    for key, row in ref["series"].items():
        same(r["series"][key]["coefficients"], row["coefficients"])


@pytest.mark.parametrize("unit", [1, 10, 1000])
@pytest.mark.parametrize("options", [{}, {"algorithm": GRAPH}])
def test_vanishing_mean_in_any_energy_unit(options, unit):
    # <Sy> is zero by symmetry but not by a parity rule. Its rounding
    # noise grows as the n-th power of the energy unit.
    results = []
    for u in (1, unit):
        m = glc.model(field=[.2*u, 0, .4*u])
        a, b = m.add_spin(2.5), m.add_spin(2.5, [.5])
        m.add_exchange(a, b, [0], u)
        c = glc.high_temperature(m, order=8, **options)
        c.add_static_structure_factor({"y": glc.spin("y")})
        results.append(c.run(threads=1).covariance("y", "y", momentum=[.3]).coefficients)
    for n, (x, y) in enumerate(zip(*results)):
        assert y / unit**n == pytest.approx(x, rel=1e-9, abs=1e-9)


def test_automatic_thermal_kernel_high_spin():
    # Matrix graphs of six spin-two sites exceed the default workspace.
    m = lattice("square", 2, [[1, .3, 0], [-.3, 1, 0], [0, 0, 1]])
    c = glc.high_temperature(m, order=6, algorithm=GRAPH)
    c.add_observable("z", glc.spin("z"))
    assert c.run(threads=1)["kernel"] == "local_product_graph"


def test_local_products_repeated_dimer_and_disconnected_cells():
    # Two independent spin-half dimers with unit Pauli zz coupling.
    # E per site = -tanh(beta)/2, including the highest allowed power.
    m = glc.model()
    a, b, c, d = (m.add_spin(.5, [i/4]) for i in range(4))
    m.add_exchange(a, b, [0], diag(0, 0, 4))
    m.add_exchange(c, d, [0], diag(0, 0, -4))
    r = product_calculation(m, 12).run(threads=1)
    same(r.energy.coefficients, [0, -.5, 0, 1/6, 0, -1/15, 0, 17/630, 0, -31/2835,
                                 0, 691/155925])
    assert r["abstract_graphs"]["connected_multisets"] == 22


def test_local_products_directed_variable_ranks():
    # One-, two- and three-channel tensors with a noncommuting onsite field.
    # Reverse each edge and transpose J. Rotation of the cached trace axes
    # must preserve the contraction even with different local dimensions.
    def solve(reverse, kernel):
        m = glc.model(field=[.13, .1, -.27])
        a, b, c = (m.add_spin(s, [i/3]) for i, s in enumerate([.5, 1, 1.5]))
        for i, j, tensor in ((a, b, [[0, 0, 0], [.25, .13, 0], [0, 0, 0]]),
                             (c, b, [[.51, .31, 0], [0, 0, 0], [.15, .2, .09]]),
                             (a, c, [[.1, .2, .3], [-.2, .1, .1], [0, .4, .3]])):
            if reverse:
                i, j, tensor = j, i, list(map(list, zip(*tensor)))
            m.add_exchange(i, j, [0], tensor)
        calc = glc.high_temperature(m, order=6, field_order=4, algorithm=GRAPH,
                                    limits={"thermal_graph_kernel": kernel})
        calc.add_observable("z", glc.spin("z", weights=[1, -.2, .31]))
        return calc.run(threads=1)
    r = solve(False, "products")
    check_products(r, solve(True, "products"))
    check_products(r, solve(False, "general"))


@pytest.mark.parametrize("size,expect", [
    (4, "matrix_site_graph"), (5, "local_product_graph"),
])
def test_finite_dispatch_per_component_and_winding(size, expect):
    # Each five-site ring has 4**4*size states. Their tensor product is irrelevant.
    def solve(winding, bridge, kernel="auto"):
        m = glc.model(field=[.2, 0, .4])
        sites = [m.add_spin(1.5 if i % 5 != 4 else (size-1)/2, [i/10]) for i in range(10)]
        for a in (0, 5):
            for i, d in enumerate((1, 0, 1, -1, -1 + winding)):
                m.add_exchange(sites[a+i], sites[a+(i+1) % 5], [d], .3)
        m.add_exchange(sites[0], sites[5], [1], bridge)
        calc = glc.high_temperature(m, order=2, algorithm=GRAPH,
                                    limits={"thermal_graph_kernel": kernel})
        return calc.run(threads=1)

    finite = solve(0, 0)
    assert finite["kernel"] == expect
    assert solve(1, 0)["kernel"] == "local_product_graph"
    assert solve(0, .5)["kernel"] == "local_product_graph"
    for kernel in ("general", "products"):
        same(finite.energy.coefficients, solve(0, 0, kernel).energy.coefficients)


@pytest.mark.parametrize("order,metric", [(11, "mean"), (9, "mean"), (8, "cov"), (6, "m4")])
def test_finite_dispatch_deep_small_graph(order, metric):
    m = glc.model(field=[.2, 0, .4])
    sites = [m.add_spin(1, [i/3]) for i in range(3 if order in (8, 9) else 2)]
    for i, a in enumerate(sites):
        if i or len(sites) == 3:
            m.add_exchange(sites[i-1], a, [0], 1)

    def solve(**options):
        c = glc.high_temperature(m, order=order, **options)
        if metric == "cov":
            c.add_static_structure_factor({"y": glc.spin("y")})
        elif metric == "m4":
            c.add_frequency_moments({"z": glc.spin("z")}, powers=[4])
        else:
            c.add_observable("z", glc.spin("z"))
        return c.run(threads=THREADS)

    r, forced = solve(algorithm=GRAPH), solve(algorithm=GRAPH, limits={"thermal_graph_kernel": "general"})
    assert r["kernel"] == forced["kernel"] == "matrix_site_graph"
    if metric == "cov":
        series = lambda a: a.covariance("y", "y", momentum=[.31])
    elif metric == "m4":
        series = lambda a: a.frequency_moment("z", 4, momentum=[.31])
    else:
        series = lambda a: a.susceptibility("z")
    assert series(r).coefficients == series(forced).coefficients
    same(series(r).coefficients, series(solve()).coefficients)


def test_finite_dispatch_workspace_per_worker():
    m = glc.model(field=[.2, 0, .4])
    a, b = m.add_spin(2), m.add_spin(2, [.5])
    m.add_exchange(a, b, [0], .7)

    def solve(n, budget, threads=1, kernel="auto"):
        c = glc.high_temperature(m, order=n, algorithm=GRAPH,
                                 limits=dict(thermal_graph_kernel=kernel,
                                             max_local_workspace_bytes=budget))
        c.add_observable("z", glc.spin("z"))
        return c.run(threads=threads)

    # Eight complex matrices for a single source with one tangent.
    required = solve(3, 2**20, kernel="general")["abstract_graphs"]["largest_workspace_bytes"]
    assert required > 0
    for workers in set((1, THREADS)):
        budget = required * workers
        r = solve(3, budget, workers)
        assert r["kernel"] == "matrix_site_graph"
        p = solve(3, budget-1, workers)
        assert p["kernel"] == "local_product_graph"
        same(p.susceptibility("z").coefficients, r.susceptibility("z").coefficients)
        for n, kernel in ((3, "general"), (10, "auto")):
            with pytest.raises((RuntimeError, ValueError), match="max_local_workspace_bytes"):
                solve(n, budget-1, workers, kernel)
