"""Noncommuting thermal source derivatives, per-spin normalization and reuse."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import json
import os
import runpy
import subprocess
import pytest
import glc

AXES = glc.magnetic_moments()


def test_builder_example_matches_direct_sources():
    example = Path(__file__).resolve().parents[1] / "examples/python/thermal_response.py"
    calculation = runpy.run_path(str(example))["calculation"]
    model = glc.load_example("anisotropic_chain")["model"]
    sources = AXES + [
        dict(name="Lz", kind="spin", direction=[0, 0, 1], weights=[1, -1]),
        dict(name="B", kind="bond", bond_indices=[0],
             tensor=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ]
    control = dict(model=model, expansion=dict(kind="high_temperature", order=4),
                   observables=sources)
    expected = glc.run(control, threads=1)
    actual = calculation(4).run(threads=1)
    assert actual.observable_names == expected.observable_names == ("Mx", "My", "Mz", "Lz", "B")
    assert actual.series_names == expected.series_names
    for name in actual.series_names:
        assert actual.series(name).coefficients == pytest.approx(expected.series(name).coefficients)


G = [[1., .25, 0.], [.2, 1.3, .1], [-.3, 0., .8]]
J = [[.4, .1, .07], [-.16, -.23, .12], [.06, -.08, .55]]
B = [[0., .7, .07], [-.2, .13, .12], [.06, -.08, .35]]
FIELD = [.16, -.18, .33]
MU = 1.3


def case(order, model, qs):
    return dict(model=model, expansion=dict(kind="high_temperature", order=order), observables=qs)


def same(a, b, eps=5e-12):
    assert a.variable == b.variable == "beta" and a.order == b.order
    assert a.coefficients == pytest.approx(b.coefficients, abs=eps, rel=eps)


def test_field_response_and_round_trip(tmp_path):
    c = case(8, dict(sites=[{}], field=[0, 0, 1]), AXES)
    r = glc.run(c)
    assert r.observable_names == ("Mx", "My", "Mz")
    # 1/2 tanh(beta/2) and its longitudinal field derivative.
    m = [0, .25, 0, -1/48, 0, 1/480, 0, -17/80640]
    assert r.expectation("Mz").coefficients == pytest.approx(m)
    assert r.susceptibility("Mz").coefficients == pytest.approx([k*v for k, v in enumerate(m)])
    for axis in ("Mx", "My"):
        assert r.susceptibility(axis).coefficients == pytest.approx(m)
        assert r.susceptibility(axis, "Mz").coefficients == pytest.approx([0]*8)
    assert r.series("log_partition_per_site").order == 8
    path = tmp_path / "thermal.json"
    r.save(path)
    t = glc.Result.load(path)
    same(t.susceptibility_tensor(["My", "Mz"])[1][0], r.susceptibility("My", "Mz"))
    with pytest.raises(KeyError):
        t.susceptibility("typo")


def test_g_and_normalization():
    qs = AXES + glc.magnetic_moments(prefix="A", weights=[1, 0])
    c = case(2, dict(mu_b=MU, sites=[dict(g=G), dict(twice_spin=2)]), qs)
    r = glc.run(c)
    for i, j in product(range(3), repeat=2):
        aa = sum(x*y for x, y in zip(G[i], G[j]))*MU**2/4
        bb = 2*MU**2/3 if i == j else 0
        x, y = "xyz"[i], "xyz"[j]
        assert r.susceptibility("M"+x, "A"+y, per="cell").coefficients == pytest.approx([0, aa])
        assert r.susceptibility("M"+x, "M"+y).coefficients == pytest.approx([0, (aa+bb)/2])


def dimer(order=12):
    sites = [dict(g=G), dict(position=[.5])]
    bonds = [dict(a=0, b=1, delta=[0], J=J)]
    qs = AXES + [dict(name="Lz", kind="spin", direction=[0, 0, 1], weights=[1, -1]),
                 dict(name="B", kind="bond", bond_indices=[0], tensor=B)]
    return case(order, dict(sites=sites, bonds=bonds, field=FIELD, mu_b=MU), qs)


def test_independent_dimer_and_mixed_kubo():
    np = pytest.importorskip("numpy")
    c = dimer()
    r = glc.run(c)
    # Exact finite-temperature Lehmann sum over a pair of spin halves.
    spins = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])/2
    a = np.array([np.kron(np.eye(2), s) for s in spins])
    b = np.array([np.kron(s, np.eye(2)) for s in spins])

    def bond(t):
        return sum(t[i][j]*a[i]@b[j] for i, j in product(range(3), repeat=2))

    moments = MU*(np.einsum("ij,jab->iab", G, a)+b)
    ops = [*moments, a[2]-b[2], bond(B)]
    h = bond(J)-sum(v*m for v, m in zip(FIELD, moments))
    e, u = np.linalg.eigh(h)
    ops = [u.conj().T @ op @ u for op in ops]
    beta = .12
    w = np.exp(-beta*e)
    prob = w/sum(w)
    kubo = beta*np.diag(prob)
    for i, j in product(range(4), repeat=2):
        if i != j:
            kubo[i,j] = (prob[i]-prob[j])/(e[j]-e[i])
    mean = [(prob @ op.diagonal()).real for op in ops]
    assert r.series("energy_per_cell").evaluate(beta) == pytest.approx(e @ prob, abs=2e-12)
    for i, x in enumerate(r.observable_names):
        assert r.expectation(x).evaluate(beta) == pytest.approx(mean[i]/2, abs=2e-12)
        for j, y in enumerate(r.observable_names):
            chi = (kubo * ops[i] * ops[j].T).sum().real - beta*mean[i]*mean[j]
            assert r.susceptibility(x,y).evaluate(beta) == pytest.approx(chi/2, abs=2e-12)
    assert abs(r.susceptibility("Mx", "B").evaluate(beta)) > 1e-6
    c["observables"][-1] = dict(name="B", kind="bond", bond_indices=[0], matrices=[bond(B)])
    other = glc.run(c)
    for x in r.observable_names:
        same(other.susceptibility("B", x), r.susceptibility("B", x))


def test_composite_dimer_equivalent_to_spin_cell():
    block = glc.Block()
    a = block.add_spin(.5, g=G)
    b = block.add_spin(.5, position=[.5])
    block.add_exchange(a, b, J=J)
    model = glc.Model(field=FIELD, mu_b=MU)
    model.add_site(block)
    c = dimer(8)
    qs = deepcopy(c["observables"])
    qs[-1] = dict(name="B", kind="components", components=[
        dict(a=0, left="S0."+"xyz"[i], b=0, right="S1."+"xyz"[j], delta=[0], coefficient=B[i][j])
        for i, j in product(range(3), repeat=2)])
    ordinary = glc.run(c)
    local = glc.run(model.request(kind="high_temperature", order=8, observables=qs))
    for name in ordinary.series_names:
        same(ordinary.series(name), local.series(name))


@pytest.mark.parametrize("half,graphs", [(True, True), (False, False)])
def test_anisotropic_chain_and_polarization(half, graphs):
    c = dimer(6)
    c["model"]["bonds"].append(dict(a=1, b=0, delta=[1], J=B))
    c["observables"].append(dict(name="B2", kind="bond", bond_indices=[1], tensor=J))
    c["limits"] = dict(thermal_half_powers=half, thermal_graphs=graphs,
                       sector_blocks=graphs, selection_rules=graphs, max_states=256,
                       worker_batch_size=3, threads=3 if glc.has_openmp else 1)
    result = glc.run(c)
    single = deepcopy(c)
    qs = single.pop("observables")
    single["limits"] = dict(max_states=256)
    for q in qs:
        r = glc.run(dict(single, observable=q))
        same(result.expectation(q["name"]), r.series("observable_per_site"))
        same(result.susceptibility(q["name"]), r.series("susceptibility_per_site"))
        for key in ("log_partition", "entropy_over_kB", "heat_capacity_over_kB", "energy"):
            same(result.series(key+"_per_cell"), r.series(key+"_per_cell"))
    for x, y, plus in [
        ("Mx", "My", dict(kind="moment", direction=[1, 1, 0])),
        ("B", "B2", dict(kind="bond", bond_indices=[0,1], tensors=[B, J]))]:
        combined = glc.run(dict(single, observable=plus)).series("susceptibility_per_site")
        a, b = result.susceptibility(x), result.susceptibility(y)
        expect = [(c-u-v)/2 for c, u, v in zip(combined.coefficients, a.coefficients, b.coefficients)]
        assert result.susceptibility(x, y).coefficients == pytest.approx(expect, abs=3e-12)
        same(result.susceptibility(x, y), result.susceptibility(y, x))


def test_source_only_support_and_disconnected_parts():
    # The Hamiltonian has no edge. A probe creates an edge, one other
    # channel is the identity, and two opposite channels must not cancel.
    zero = [[0]*3]*3
    identity = [[1, 0], [0, 1]]
    qs = [dict(kind="bond", tensor=J, bond_indices=[0], name="J"),
          dict(kind="bond", tensor=[[-x for x in row] for row in J], bond_indices=[0], name="neg"),
          dict(kind="onsite", name="I", matrices=[identity, identity]), *AXES]
    c = case(5, dict(sites=[{}, {}], bonds=[dict(a=0, b=1, delta=[0], J=zero)]), qs)
    r = glc.run(c)
    assert r.expectation("I").coefficients == pytest.approx([1,0,0,0,0])
    for name in r.observable_names:
        assert r.susceptibility(name,"I").coefficients == pytest.approx([0]*5)
    expected = sum(x*x for row in J for x in row)/32
    assert r.susceptibility("J","neg").coefficients == pytest.approx([0,-expected,0,0,0])


def test_generic_local_matrix_and_reversed_edge():
    model = glc.Model()
    x, y = [[0, 1], [1, 0]], [[0, -1j], [1j, 0]]
    model.add_local([[0, 0], [0, 1]], dict(X=x, Y=y))
    def component(first, second, delta):
        return dict(a=0, left=first, b=0, right=second, delta=[delta])
    qs = [dict(name="XY", components=[component("X","Y",1)]),
          dict(name="YX", components=[component("Y","X",-1)]),
          dict(name="Z", kind="onsite", matrices=[[[1,0],[0,-1]]])]
    c = model.request(kind="high_temperature", order=5, observables=qs)
    r = glc.run(c)
    assert "observable_0_per_site" not in r.series_names
    with pytest.raises(ValueError, match="physical spin"):
        r.expectation("XY")
    same(r.susceptibility("XY", per="cell"), r.susceptibility("XY", "YX", per="cell"))
    assert r.susceptibility("XY", per="cell").coefficients[1] == pytest.approx(1.)
    with pytest.raises((RuntimeError, ValueError), match="workspace|byte limit"):
        glc.run(dict(c, limits=dict(max_local_workspace_bytes=100)))


@pytest.mark.skipif(not glc.has_spglib, reason="spglib unavailable")
def test_symmetry_and_graph_reuse():
    c = glc.load_example("heisenberg_square")
    c.pop("observable", None)
    c.update(observables=AXES+[dict(name="edge_x", kind="bond", tensor=J, bond_indices=[0])])
    c["expansion"]["order"] = 5
    c["limits"] = dict(max_states=128)
    ref = glc.run(c, symmetry=False)
    for action in ("fixed", "axial"):
        c["symmetry"] = dict(enabled=True, action=action)
        r = glc.run(c)
        assert glc.symmetry(c)["verified_operations"] == r["symmetry"]["verified_operations"]
        for key in r.series_names:
            same(ref.series(key), r.series(key))
    c["observables"] = AXES
    c["symmetry"] = dict(enabled=True)
    r = glc.run(c, threads=3 if glc.has_openmp else 1)
    assert r["cluster_orbits"] < r["cluster_count"]
    assert r["kernel_cache"]["hits"] > 0
    ref = glc.run(c, threads=1)
    assert r["series"] == ref["series"]


def test_path_contraction_and_mixed_endpoint_assignments():
    c = dimer(6)
    c["model"].pop("field")
    c["model"]["bonds"].append(dict(a=1, b=0, delta=[1], J=J))
    c["observables"] = AXES + glc.magnetic_moments(prefix="A", weights=[1, 0])
    fast = glc.run(c)
    direct = glc.run(dict(c, limits=dict(thermal_path_weights=False)))
    assert fast["thermal_response"]["finite_traces"] < direct["thermal_response"]["finite_traces"]
    assert abs(fast.susceptibility("Mx", "Ay").coefficients[-1]) > 1e-7
    for key in fast.series_names:
        same(fast.series(key), direct.series(key))


def test_higher_spin_nonlinear_probe():
    # Traceless rank two with a scalar offset. The next path term needs
    # the finite kernel even when the other endpoint is a linear spin.
    q = dict(name="Sz2", kind="onsite", matrices=[[[1,0,0],[0,0,0],[0,0,1]]])
    model = dict(sites=[dict(twice_spin=2)], bonds=[dict(a=0, b=0, delta=[1], J=J)])
    c = case(5, model, [q, AXES[0]])
    fast = glc.run(c)
    direct = glc.run(dict(c, limits=dict(thermal_path_weights=False, selection_rules=False,
                                         max_states=729, thermal_half_powers=False)))
    for key in fast.series_names:
        same(fast.series(key), direct.series(key))
    assert fast.expectation("Sz2").coefficients[0] == pytest.approx(2/3)


def test_periodic_composite_ladder():
    rung = glc.Block()
    a = rung.add_spin(.5, position=[0, -.25])
    b = rung.add_spin(.5, position=[0, .25])
    rung.add_exchange(a, b, J=1.)
    model = glc.Model()
    site = model.add_site(rung)
    for i in (a, b):
        model.add_exchange(site[i], site[i], shift=[1], J=.7)
    qs = AXES + glc.magnetic_moments(prefix="L", weights=[1, -1])
    c = model.request(kind="high_temperature", order=4, observables=qs)
    local = glc.run(c, symmetry=glc.has_spglib, threads=3 if glc.has_openmp else 1)
    assert local["full_solves"] > 0 and local["largest_cluster_states"] > 0
    assert local["largest_dense_workspace_estimate"] > 0
    assert local["peak_batch_dense_workspace_estimate"] >= local["largest_dense_workspace_estimate"]
    if glc.has_spglib:
        assert local["symmetry"]["verified_operations"] > 0
    def exchange(i, j, distance, strength):
        return dict(a=i, b=j, delta=[distance],
                    J=[[strength*int(k==l) for l in range(3)] for k in range(3)])
    bonds = [exchange(0,1,0,1.), exchange(0,0,1,.7), exchange(1,1,1,.7)]
    ordinary = glc.run(case(4, dict(sites=[{}, dict(position=[0,.5])], bonds=bonds), qs))
    for key in ordinary.series_names:
        same(ordinary.series(key), local.series(key))
    with pytest.raises(ValueError, match="vacuum bridge"):
        glc.run(dict(c, limits=dict(require_vacuum_bridge=True)))


@pytest.mark.skipif("GLC_TEST_BINARY" not in os.environ, reason="requires CLI")
def test_cli_parity(tmp_path):
    c = dimer(6)
    path = tmp_path / "thermal.json"
    path.write_text(json.dumps(c))
    data = json.loads(subprocess.check_output([os.environ["GLC_TEST_BINARY"], "run", path]))
    result = glc.run(c)
    assert data["thermal_response"] == result["thermal_response"]
    for name in result.series_names:
        assert data["series"][name]["coefficients"] == pytest.approx(result.series(name).coefficients)


def test_bad_requests_fail():
    c = dimer(4)
    for change in [dict(observables=[]), dict(observable=AXES[0]), dict(observables=[{}]),
                   dict(observables=[dict(AXES[0], wieghts=[1, -1])]),
                   dict(observables=[dict(c["observables"][-1], bond_indices=[0,0])]),
                   dict(observables=[AXES[0]]*2), dict(observables=[dict(name="")]),
                   dict(expansion=dict(kind="high_temperature", order=4, arithmetic="rational")),
                   dict(expansion=dict(kind="high_field", order=4)),
                   dict(observables=[dict(kind="bond", name="Q", bond_indices=[0],
                                          matrices=[[[1,2],[3,4]]])])]:
        with pytest.raises((ValueError, RuntimeError)):
            glc.run(dict(c, **change))
    with pytest.raises((ValueError, RuntimeError), match="Hermitian"):
        glc.run(case(4, dict(sites=[{}]), [dict(name="bad", kind="onsite", matrices=[[[1,2],[3,4]]])]))


@pytest.mark.parametrize("cache", [0, 16384, 64 << 20])
def test_profile_and_ordered_preparation(cache):
    # Include a partially filled cache and batches with repeated graph keys.
    c = glc.load_example("heisenberg_square")
    c["expansion"]["order"] = 7
    c["symmetry"] = dict(enabled=False)
    limits = c["limits"] = dict(threads=4 if glc.has_openmp else 1, worker_batch_size=97,
                              kernel_cache_bytes=cache, thermal_parallel_prepare=False,
                              thermal_connected_subsets=False)
    original = glc.run(c)
    assert "thermal_work_seconds" not in original
    for prepare, connected in ((True, False), (False, True), (True, True)):
        limits.update(thermal_profile=True, thermal_parallel_prepare=prepare,
                      thermal_connected_subsets=connected)
        r = glc.run(c)
        for key in ("series", "cluster_count", "cluster_orbits", "clusters_pruned",
                    "kernel_cache", "kernel_batching", "weight_storage",
                    "forbidden_weight_residual", "known_thermal_prefixes"):
            assert r.get(key) == original.get(key), key
        phases, work = r["phase_seconds"], r["thermal_work_seconds"]
        assert phases["total"] >= phases["cluster_loop"] >= phases["solve"] > 0
        assert phases["enumeration"] > 0
        if cache and glc.has_openmp:
            assert phases["prepare"] > 0 and phases["publish"] > 0
            assert r["kernel_batching"]["cluster_limit"] == 97
        assert all(x >= 0 for x in work.values())
        assert work["operator_assembly"] > 0 and work["finite_trace"] > 0
        assert work["subcluster_subtraction"] > 0
        assert (work["graph_isomorphism"] > 0) == bool(cache)


@pytest.mark.parametrize("order", [5, 6])
def test_profile_mixed_sources(order):
    # Complex interactions and a transverse field join spin sectors. Test
    # the first, intermediate and final steps of both half-power parities.
    c = dimer(order)
    c["model"]["bonds"].append(dict(a=1, b=0, delta=[1], J=B))
    c["limits"] = dict(threads=3 if glc.has_openmp else 1, thermal_profile=True)
    accelerated = glc.run(c)
    assert accelerated["thermal_work_seconds"]["finite_trace"] > 0
    assert accelerated["spin_reversal"]["largest_dense_block"] >= 16
    c["limits"].update(thermal_profile=False, thermal_half_powers=False,
                       thermal_connected_subsets=False, thermal_parallel_prepare=False)
    direct = glc.run(c)
    for name in direct.series_names:
        same(accelerated.series(name), direct.series(name))


def test_composite_profile():
    block = glc.Block()
    a, b = block.add_spin(.5), block.add_spin(.5, position=[.5])
    block.add_exchange(a, b, J=J)
    model = glc.Model(field=FIELD)
    model.add_site(block)
    request = model.request(kind="high_temperature", order=7, observables=AXES,
                            limits=dict(thermal_profile=True))
    r = glc.run(request)
    assert r["phase_seconds"]["total"] >= r["phase_seconds"]["cluster_loop"]
    assert r["thermal_work_seconds"]["operator_assembly"] > 0
    request["limits"].update(thermal_profile=False, thermal_connected_subsets=False,
                             thermal_half_powers=False)
    plain = glc.run(request)
    assert "thermal_work_seconds" not in plain
    for name in plain.series_names:
        same(r.series(name), plain.series(name))

@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("mode", ["floating", "quad"])
def test_spatial_kubo_transverse_spin(backend, mode, tmp_path):
    if mode == "quad" and not glc.has_quad:
        pytest.skip("requires quad")
    m = glc.model(field=[0, 0, 2])
    m.add_spin(.5)
    c = glc.high_temperature(m, order=6, backend=backend, arithmetic=mode)
    c.add_observable("x", glc.spin("x"))
    c.add_susceptibility("x", spatial=True)
    c.add_covariances()
    data = c.request()
    assert not data["susceptibilities"]
    r = c.run(threads=1)
    r.save(tmp_path / "r.json")
    loaded = glc.Result.load(tmp_path / "r.json")
    for value in (r, loaded):
        for q in ([0], [.5], [-.283]):
            a = value.susceptibility("x", momentum=q)
            b = value.static_structure_factor("x", momentum=q)
            assert a.coefficients == pytest.approx([0, .25, 0, -1/12, 0, 1/30], abs=1e-15, rel=0)
            assert b.coefficients == (.25, 0, 0, 0, 0, 0, 0)
            assert a.variable == b.variable == "beta"


def test_spatial_square_primitive_cell(tmp_path):
    import math
    cell = glc.unit_cell([1, 0], [0, 1])
    cell.add_site([0, 0])
    m = glc.model(cell, spin=.5)
    m.add_exchange(glc.neighbours(cell), 1)
    calc = glc.high_temperature(m, order=7, symmetry=glc.has_spglib)
    calc.add_expectation("z", glc.spin("z"))
    calc.add_susceptibility("z", spatial=True)
    r = calc.run(threads=2 if glc.has_openmp else 1)
    r.save(tmp_path / "square.json")
    r = glc.Result.load(tmp_path / "square.json")
    for q in ([0, 0], [.5, .5], [.31, .17], [1.31, -.83]):
        c = r.susceptibility("z", momentum=q)
        assert c.coefficients[:3] == pytest.approx([0, .25, -sum(math.cos(math.tau*v) for v in q)/8])
        assert c.order == 6
    for sign in (1, -1):
        doubled, _ = glc.supercell(m, [2, 2])
        ctrl = glc.high_temperature(doubled, order=7)
        ctrl.add_observable("s", glc.spin("z", weights=[1, sign, sign, 1]))
        chi = ctrl.run(threads=1).susceptibility("s")
        q = [0, 0] if sign == 1 else [.5, .5]
        assert chi.coefficients == pytest.approx(r.susceptibility("z", momentum=q).coefficients,
                                                 abs=1e-14, rel=0)


@pytest.mark.parametrize("backend", ["spin", "local"])
def test_spatial_selection_and_basis_phase(backend):
    import cmath
    from math import tau
    m = glc.model()
    a = m.add_spin(.5, [0])
    b = m.add_spin(.5, [.25])
    m.add_exchange(a, b, [1], 1)
    c = glc.high_temperature(m, order=5, backend=backend)
    c.add_observable("a", glc.spin("z", weights=[1, 0]))
    c.add_expectation("b", glc.spin("z", weights=[0, 1]))
    c.add_susceptibility("b", "a")
    c.add_susceptibility("a", "b", spatial=True)
    with pytest.raises(ValueError, match="duplicate"):
        c.add_susceptibility("b", "a", spatial=True)
    r = c.run(threads=1)
    assert r.susceptibility("a").order == 4
    with pytest.raises(ValueError, match="spatial=True"):
        r.susceptibility("a", momentum=[.25])
    with pytest.raises(ValueError, match="not requested"):
        r.susceptibility("b")
    c.add_susceptibility("a", spatial=True)
    c.add_susceptibility("b", spatial=True)
    r = c.run(threads=1)
    for q in (.23, -.23, 1):
        phase = cmath.exp(1j*tau*1.25*q)
        tensor = r.susceptibility_tensor(momentum=[q], per="cell")
        ab = tensor[0][1].coefficients
        assert ab[2] == pytest.approx(-phase/16)
        assert ab == pytest.approx([phase*v for v in r.susceptibility("a","b",per="cell").coefficients])
        assert tensor[1][0].coefficients == pytest.approx([z.conjugate() for z in ab])
        mixed = r.susceptibility({"a": 2, "b": -1}, momentum=[q])
        assert mixed.coefficients == pytest.approx(
            [(4*x+y-4*z.real)/2 for x,y,z in zip(tensor[0][0].coefficients,
                                                   tensor[1][1].coefficients,ab)])


@pytest.mark.parametrize("spec", ["ising", "planar", "heisenberg"])
@pytest.mark.parametrize("order", [2, 5])
def test_classical_spatial_covariance(spec, order):
    m = glc.model(field=[.3, .2, -.17])
    a = m.add_spin(getattr(glc, "classical_" + spec)())
    m.add_exchange(a, a, [1], J)
    c = glc.high_temperature(m, order=order)
    c.add_expectation({"a": glc.spin([1, 1, 1]), "b": glc.spin([1, -1, .5])})
    c.add_susceptibility("a", "b", spatial=True)
    c.add_covariances()
    r = c.run(threads=1)
    for q in ([0], [.27], [-.41], [.5]):
        s = r.static_structure_factor("a", "b", momentum=q)
        chi = r.susceptibility("a", "b", momentum=q)
        assert chi.coefficients == pytest.approx([0, *s.coefficients[:-2]], abs=2e-14, rel=0)


def test_spatial_old_results_and_request_validation():
    m = glc.model()
    m.add_spin(.5)
    c = glc.high_temperature(m, order=4)
    c.add_observable("x", glc.spin("x"))
    r = c.run(threads=1)
    assert r.susceptibility("x", momentum=[0]).coefficients == r.susceptibility("x").coefficients
    with pytest.raises(ValueError, match="spatial=True"):
        r.susceptibility("x", momentum=[.1])
    with pytest.raises(ValueError, match="finite"):
        r.susceptibility("x", momentum=[float("nan")])
    with pytest.raises(TypeError):
        c.add_susceptibility("x", spatial=1)
    c.add_susceptibility("x", spatial=True)
    bad = c.request()
    bad["susceptibilities"] = [["x", "x"]]
    with pytest.raises((ValueError, RuntimeError), match="already includes"):
        glc.run(bad)
    for kw in (dict(arithmetic="rational"), dict(field_order=4)):
        c = glc.high_temperature(m, order=4, **kw)
        c.add_observable("x", glc.spin("x"))
        with pytest.raises(ValueError, match="spatial"):
            c.add_susceptibility("x", spatial=True)


@pytest.mark.parametrize("route", ["spin", "quad", "local", "graphs", "classical"])
def test_spatial_kubo_displacements_by_name(route, tmp_path):
    # The stored rows are indexed by component. Named sources must select
    # the same rows as an explicit sum over sites, for each displacement.
    if route == "quad" and not glc.has_quad:
        pytest.skip("requires quad")
    spin = glc.classical_spin(3) if route == "classical" else .5
    m = glc.model(field=[0, 0, 0] if route in ("graphs", "classical") else [.04, .01, .3])
    a, b = m.add_spin(spin), m.add_spin(spin, [.35])
    link = m.add_exchange(a, b, [0], .7)
    m.add_exchange(b, a, [1], -.35)
    kwargs = {"quad": dict(arithmetic="quad"), "local": dict(backend="local"),
              "graphs": dict(algorithm="abstract_graphs")}.get(route, {})
    c = glc.high_temperature(m, order=4, **kwargs)
    c.add_observable({"x": glc.spin([.4, .3, .8]), "w": glc.spin("z", weights=[1, -.5])})
    names = ["x", "w"]
    if route in ("spin", "quad", "local"):
        c.add_observable("B", glc.bond_operator(link.bond, 1))
        names.append("B")
    for i, u in enumerate(names):
        for v in names[i:]:
            c.add_susceptibility(u, v, spatial=True)
    c.run(threads=1).save(tmp_path / "r.json")
    r = glc.Result.load(tmp_path / "r.json")

    def total(rows):
        return [sum(row) for row in zip(*(x.coefficients for x in rows))]
    close = lambda x, y: x == pytest.approx(y, abs=1e-14, rel=1e-12)
    for u in names:
        for v in names:
            uniform = r.susceptibility(u, v, momentum=[0], per="cell").coefficients
            assert close(total(r.susceptibility_at(u, v, delta=[d]) for d in range(-4, 5)), uniform)
            if "B" in (u, v):
                continue
            for d in (-1, 0, 1):
                sites = total(r.susceptibility_at((u, i), (v, j), delta=[d])
                              for i in (0, 1) for j in (0, 1))
                assert close(sites, r.susceptibility_at(u, v, delta=[d]).coefficients)
            assert any(r.susceptibility_at(u, v, delta=[1]).coefficients)
    assert close(r.susceptibility_at("x", delta=[1]).coefficients,
                 r.susceptibility_at("x", "x", delta=[1]).coefficients)
    mixed = r.susceptibility_at({"x": 2, "w": -1}, "x", delta=[1]).coefficients
    parts = [r.susceptibility_at(n, "x", delta=[1]).coefficients for n in ("x", "w")]
    assert close(mixed, [2*x-w for x, w in zip(*parts)])
