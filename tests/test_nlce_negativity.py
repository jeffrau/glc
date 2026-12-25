"""Finite-temperature partial transposes and linked spatial cuts."""
import math

import pytest

import glc


plane = [([1], .25)]
grid = [0., .9, 1.3, 3., 8.]


def dimer(j=1):
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], j)
    return m


def chain(ising=False, spin=.5):
    m = glc.model(field=[0, 0, int(ising)])
    a = m.add_spin(spin)
    m.add_exchange(a, a, [1], [[-2, 0, 0], [0, 0, 0], [0, 0, 0]] if ising else 1)
    return m


def measure(m, n=1, betas=grid, planes=plane, scheme=None, **options):
    c = glc.nlce(m, order=n, expansion=scheme or glc.cells(), betas=betas, **options)
    return glc.log_negativity(c, planes=planes)


@pytest.mark.parametrize("arithmetic", ["double", "floating"])
@pytest.mark.parametrize("split", [True, False])
def test_singlet_onset_and_thermodynamics(arithmetic, split, tmp_path):
    onset = math.log(3)
    betas = [3., 0., onset-1e-9, onset, onset+1e-9, 2000., 3.]
    c = glc.nlce(dimer(), order=1, expansion=glc.cells(), betas=betas, arithmetic=arithmetic,
                 limits={"sector_blocks": split})
    before = c.request()
    r = glc.log_negativity(c, planes=plane)
    assert c.request() == before
    assert isinstance(r, glc.NLCELogNegativity) and r.codimension == 1
    assert tuple(betas) == r.betas
    expected = [max(0., math.log(2/(1+3*math.exp(-b)))) for b in betas]
    assert r.at_order(1) == pytest.approx(expected, abs=3e-14, rel=0)
    assert r.at_order(1)[4] > 0
    assert r["negativity_diagnostics"]["max_trace_error"] < 1.e-13
    assert r["negativity_diagnostics"]["max_small_negative_mass"] < 1.e-13
    therm = c.run()
    for a, b in [(r.log_partition(), therm.log_partition()), (r.energy, therm.energy),
                 (r.heat_capacity(), therm.heat_capacity()), (r.entropy(), therm.entropy())]:
        assert a.at_order(1) == pytest.approx(b.at_order(1), abs=1e-12)
    r.save(tmp_path / "cut.json")
    for q in [glc.Result.load(tmp_path / "cut.json"), glc.NLCELogNegativity.load(tmp_path / "cut.json"),
              glc.run(r["input"])]:
        assert q.negativity.increments == r.negativity.increments
    bad = r.to_dict()
    bad["increments"][0] = [row for row in bad["increments"][0] if row["quantity"] != "log_negativity"]
    with pytest.raises(ValueError, match="negativity"):
        glc.NLCELogNegativity(bad)


def test_zero_cases_and_degenerate_gibbs_limit():
    # All triplet states enter with equal weight at low temperature.
    assert measure(dimer(-1), betas=[1, 20, 1000]).at_order(1) == pytest.approx([0]*3, abs=2e-14)
    zz = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
    assert measure(dimer(zz)).at_order(1) == (0.,)*len(grid)
    assert measure(dimer(), planes=[([1], 0)]).at_order(1) == (0.,)*len(grid)
    assert measure(chain(), 4, betas=[0]).at_order(4) == (0.,)
    m = glc.model(field=[.5, .1, .7])
    a, b = m.add_spin(.5), m.add_spin(1, [.5])
    m.add_exchange(a, b, [0], 0.)
    assert measure(m).at_order(1) == (0.,)*len(grid)


@pytest.mark.parametrize("ising,largest,entries", [(False, 20, 924), (True, 32, 2048)])
@pytest.mark.parametrize("real", [True, False])
def test_transpose_components_and_limits(ising, largest, entries, real):
    m = chain(ising)
    opts = dict(arithmetic="double", order=6, betas=grid, solver="ed")
    c = glc.nlce(m, **opts, limits={"thermal_real_arithmetic": real})
    plan = glc.log_negativity(c, planes=plane, plan_only=True)
    assert isinstance(plan, glc.NLCEPlan)
    row = plan.orders[-1]
    assert row["largest_transpose_block"] == largest
    assert row["max_density_entries"] == entries
    assert row["distinct_cuts"] == 3
    budget = max(row["workspace_bound_bytes"] for row in plan.orders)
    limits = {"thermal_real_arithmetic": real, "max_local_workspace_bytes": budget}
    result = glc.log_negativity(glc.nlce(m, **opts, limits=limits), planes=plane,
                                threads=3 if glc.has_openmp else 1)
    for off in [{"sector_blocks": False}, {"nlce_pair_sectors": False},
                {"nlce_automorphisms": False, "nlce_graphs": False}]:
        control = glc.log_negativity(glc.nlce(m, **opts, limits=off), planes=plane, threads=1)
        if "sector_blocks" in off:
            assert control.plan.orders[-1]["largest_transpose_block"] == 64
        if "nlce_automorphisms" in off:
            assert control.plan.orders[-1]["distinct_cuts"] == 5
        for n in result.orders:
            assert result.at_order(n) == pytest.approx(control.at_order(n), abs=3e-13, rel=0)
    limits["max_local_workspace_bytes"] -= 1
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        glc.log_negativity(glc.nlce(m, **opts, limits=limits), planes=plane)


def direct(h, dims, left, betas):
    # Full-space ED, independent tensor-axis transpose and trace norm via SVD.
    import numpy as np
    e, u = np.linalg.eigh(h)
    axes = list(range(2*len(dims)))
    for i in left:
        j = i+len(dims)
        axes[i], axes[j] = j, i
    result = []
    for beta in betas:
        p = np.exp(-beta*(e-e[0]))
        rho = (u*(p/p.sum())) @ u.conj().T
        pt = rho.reshape(tuple(dims)*2).transpose(axes).reshape(rho.shape)
        result.append(np.log(np.linalg.svd(pt, compute_uv=False).sum()))
    return np.array(result)


def finite(m, shape):
    ed = pytest.importorskip("glc_ed")
    from glc_ed.bridge import from_glc
    graph = from_glc(m).finite_cluster(shape, periodic=False)
    return graph, ed.system(graph)


@pytest.mark.parametrize("seed", [11, 23, 41])
@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("arithmetic", ["floating", "double"])
def test_complex_mixed_spin_arbitrary_bipartition(seed, backend, arithmetic):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(seed)
    m = glc.model(field=[.13, .31, -.57])
    sites = [m.add_spin(s, [x]) for s, x in zip([.5, 1, .5], [0, .6, .1])]
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        m.add_exchange(sites[a], sites[b], [0], rng.normal(size=(3, 3)).tolist())
    _, f = finite(m, [1])
    expected = direct(f.h, f.dims, {1}, grid)
    assert max(expected) > .01
    for scheme, n in [(glc.sites(), 3), (glc.bonds(), 3), (glc.cells(), 1),
                      (glc.rectangles(), 1), (glc.units([sites]), 1)]:
        for planes in [plane, [([-1], -.25)]]:
            r = measure(m, n, scheme=scheme, planes=planes, arithmetic=arithmetic, backend=backend)
            np.testing.assert_allclose(r.at_order(n), expected, atol=2e-13, rtol=0)


@pytest.mark.parametrize("spin,n", [(.5, 6), (1, 4)])
@pytest.mark.parametrize("ising", [False, True])
def test_every_chain_order(spin, n, ising):
    np = pytest.importorskip("numpy")
    m = chain(ising, spin)
    c = glc.nlce(m, order=n, temperatures=[1/b for b in grid[1:]])
    r = glc.log_negativity(c, planes=plane)
    previous = np.zeros(len(grid)-1)
    for k in r.orders:
        graph, f = finite(m, [k])
        total = np.zeros_like(previous)
        for x in range(1, k):
            total += direct(f.h, f.dims, {graph.index(0, [i]) for i in range(x)}, grid[1:])
        np.testing.assert_allclose(r.at_order(k), total-previous, atol=3e-13, rtol=0)
        previous = total


def test_local_matrix_sites_mixed_radices():
    np = pytest.importorskip("numpy")
    h = np.diag([.4, -.4])
    k = np.diag([.1, .2, -.3])
    x = np.diag([1.], 1)
    y = np.diag([1., 2.], 1)
    m = glc.model()
    a = m.add_local(h.tolist(), {"u": x.tolist(), "d": x.T.tolist()})
    b = m.add_local(k.tolist(), {"u": y.tolist(), "d": y.T.tolist()}, position=[.5])
    m.add_product(a, "u", b, "d", [0], coefficient=.6j)
    m.add_product(a, "d", b, "u", [0], coefficient=-.6j)
    H = np.kron(h, np.eye(3)) + np.kron(np.eye(2), k) + .6j*(np.kron(x, y.T)-np.kron(x.T, y))
    expected = direct(H, (2, 3), {0}, grid)
    assert max(expected) > .1
    r = measure(m)
    np.testing.assert_allclose(r.at_order(1), expected, atol=1e-13, rtol=0)
    assert r.plan.orders[-1]["largest_transpose_block"] == 2
    with pytest.raises(ValueError, match="spin count"):
        _ = r.energy


@pytest.mark.parametrize("graphs", [True, False])
def test_signed_corner_rectangles_and_pure_limit(graphs):
    np = pytest.importorskip("numpy")
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, 1.7])
    a = m.add_spin(.5)
    for d in [[0, 1], [1, 0]]:
        m.add_exchange(a, a, d, [[-2, 0, 0], [0, 0, 0], [0, 0, 0]])
    opts = dict(order=6, expansion=glc.rectangles(), limits={"nlce_graphs": graphs}, solver="ed")
    betas = [1., 2., 100.]
    cuts = [([1, 0], .5), ([0, 1], .5)]
    r = glc.log_negativity(glc.nlce(m, betas=betas, **opts), planes=cuts)
    ground = glc.renyi_entropy(glc.nlce(m, ground_state=True, **opts), planes=cuts, indices=[.5])
    assert r.codimension == 2
    # At area six the only non-strip rectangles are 2x2, 2x3 and 3x2.
    totals = []
    for w, h in [(2, 2), (2, 3), (3, 2)]:
        g, f = finite(m, [w, h])
        total = np.zeros(len(betas))
        for i in range(1, w):
            for j in range(1, h):
                x = {g.index(0, [a, b]) for a in range(i) for b in range(h)}
                y = {g.index(0, [a, b]) for a in range(w) for b in range(j)}
                def neg(side):
                    return direct(f.h, f.dims, side, betas)
                total += (neg(x & y)+neg(x-y)-neg(x)-neg(y))/2
        totals.append(total)
    np.testing.assert_allclose(r.at_order(4), totals[0], atol=2e-13)
    np.testing.assert_allclose(r.at_order(6), totals[1]+totals[2]-3*totals[0], atol=3e-13)
    for n in r.orders:
        assert r.at_order(n)[-1] == pytest.approx(ground.entropy(.5).at_order(n)[0], abs=2e-13)


@pytest.mark.parametrize("complex_path", [False, True])
def test_mkl_negativity(complex_path):
    kw = dict(arithmetic="double", limits={"thermal_real_arithmetic": not complex_path})
    m = chain()
    if not glc.has_nlce_mkl:
        with pytest.raises(ValueError, match="MKL"):
            measure(m, 5, dense_solver="mkl", **kw)
        return
    a = measure(m, 5, dense_solver="mkl", **kw)
    b = measure(m, 5, dense_solver="eigen", **kw)
    routines = a.plan.orders[-1]["mkl_routines"]
    assert ("zheevd_V" if complex_path else "dsyevd_V") in routines
    assert ("zheevd_N" if complex_path else "dsyev_2stage_N") in routines
    for n in a.orders:
        assert a.at_order(n) == pytest.approx(b.at_order(n), abs=5e-13, rel=0)


def test_invalid_requests():
    c = glc.nlce(dimer(), order=1, betas=grid)
    with pytest.raises(TypeError, match="glc.nlce"):
        glc.log_negativity(glc.high_temperature(dimer(), order=2), planes=plane)
    with pytest.raises(ValueError, match="thermal"):
        glc.log_negativity(glc.nlce(dimer(), ground_state=True, order=1), planes=plane)
    with pytest.raises(TypeError, match="plan_only"):
        glc.log_negativity(c, planes=plane, plan_only=1)
    for planes in [[], [([2], .5)], [([1], float("nan"))]]:
        with pytest.raises(ValueError):
            glc.log_negativity(c, planes=planes)
    cfg = glc.log_negativity(c, planes=plane, plan_only=True).to_dict()["input"]
    for option in ["indices", "unknown"]:
        data = glc.log_negativity(c, planes=plane, plan_only=True).to_dict()["input"]
        data["expansion"]["state"][option] = [1]
        with pytest.raises(ValueError, match=option):
            glc.run(data)
    for limits in [{"nlce_sector_streaming": True}, {"nlce_measurement_basis": True},
                   {"nlce_batch_columns": 1}]:
        with pytest.raises(ValueError, match="log_negativity"):
            glc.run(dict(cfg, limits=limits))
    c.add_expectation("x", glc.spin("x"))
    with pytest.raises(ValueError, match="other measurements"):
        glc.log_negativity(c, planes=plane)
    with pytest.raises(ValueError, match="unmeasured"):
        glc.run(dict(cfg, observables=c.request()["observables"]))
    block = glc.block()
    i, j = block.add_spin(.5), block.add_spin(.5, position=[.4])
    block.add_exchange(i, j, 1)
    model = glc.model()
    model.add_site(block)
    with pytest.raises(ValueError, match="splits"):
        measure(model)


def test_weak_transition_removes_structural_blocks():
    # A nonzero transverse field connects adjacent charge sectors even
    # when a threshold on numerical matrix elements would miss it.
    for field, expected in [(0., 10), (1.e-14, 32)]:
        m = glc.model(field=[field, 0, .35])
        a = m.add_spin(.5)
        m.add_exchange(a, a, [1], 1.)
        c = glc.nlce(m, order=5, betas=grid)
        p = glc.log_negativity(c, planes=plane, plan_only=True)
        assert p.orders[-1]["largest_transpose_block"] == expected
        unreduced = measure(m, 5, limits={"sector_blocks": False})
        assert glc.log_negativity(c, planes=plane).at_order(5) == pytest.approx(
            unreduced.at_order(5), abs=1e-13, rel=0)


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_asymmetric_orthants(rank):
    np = pytest.importorskip("numpy")
    from itertools import combinations, product
    m = glc.model(glc.unit_cell([1,0,0], [0,1,0], [0,0,1]), field=[.09, .13, .02])
    coords = [(0,0,0), (.6,.7,0), (.7,0,.6), (0,.8,.8)]
    sites = [m.add_spin(.5, pos) for pos in coords]
    for i, j in combinations(range(4), 2):
        m.add_exchange(sites[i], sites[j], [0,0,0], .9+.01*i-.1*j)
    _, f = finite(m, [1,1,1])
    cuts = [(axis, .5) for axis in np.eye(3, dtype=int).tolist()[:rank]]
    target = np.zeros(len(grid))
    # Subtract each lower-dimensional face once. The common denominator
    # is the number of orthants of the full intersection.
    for k in range(1, rank+1):
        for subset in combinations(range(rank), k):
            for signs in product([False, True], repeat=k):
                part = {i for i, pos in enumerate(coords)
                        if all((pos[d] > .5) == sign for d, sign in zip(subset, signs))}
                if 0 < len(part) < len(coords):
                    target += (-1)**(rank-k)*direct(f.h, f.dims, part, grid)/2**rank
    r = measure(m, planes=cuts)
    assert r.codimension == rank
    np.testing.assert_allclose(r.at_order(1), target, rtol=0, atol=1.e-13)


def test_invariance_under_independent_local_rotations():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(40531)
    m = glc.model()
    sites = [m.add_spin(.5, [.2*i]) for i in range(5)]
    # Independent SO(3) rotations generally destroy manifest charge sectors.
    frames = []
    for site in sites:
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        frames.append(q*np.linalg.det(q))
    for i in range(4):
        m.add_exchange(sites[i], sites[i+1], [0], (frames[i].T @ frames[i+1]).tolist())
    plain = glc.model()
    S = [plain.add_spin(.5, [.2*i]) for i in range(5)]
    for a, b in zip(S, S[1:]):
        plain.add_exchange(a, b, [0], 1.)
    a = measure(m, arithmetic="double")
    b = measure(plain)
    assert a.plan.orders[0]["largest_transpose_block"] == 32
    assert b.plan.orders[0]["largest_transpose_block"] == 10
    assert a.at_order(1) == pytest.approx(b.at_order(1), abs=2.e-13, rel=0)


def test_cli_negativity(tmp_path):
    import json
    import os
    import subprocess

    binary = os.getenv("GLC_TEST_BINARY")
    if not binary:
        pytest.skip("CLI path not supplied")
    result = measure(chain(True), 5, arithmetic="double")
    request = tmp_path / "cut.json"
    request.write_text(json.dumps(glc.native_input(result["input"])))
    output = tmp_path / "response.json"
    output.write_bytes(subprocess.check_output([binary, "run", str(request)]))
    loaded = glc.Result.load(output)
    assert isinstance(loaded, glc.NLCELogNegativity)
    assert loaded.betas == result.betas
    for n in result.orders:
        assert loaded.at_order(n) == pytest.approx(result.at_order(n), abs=1e-14, rel=0)
