"""Optional matrix-free ground-state NLCE controls, including independent GLC-ED controls."""
import json
import os
import subprocess

import pytest

import glc

requires_xdiag = pytest.mark.skipif(not glc.has_xdiag, reason="optional XDiag disabled")
exchange = [[.6, .25, 0], [-.23, .4, .1], [.03, -.33, .5]]


def chain(scale=1., spin=.5, coupling=exchange, field=(.5, .4, 2.)):
    m = glc.model(field=[scale*x for x in field])
    a = m.add_spin(spin)
    m.add_exchange(a, a, [1], scale*coupling if isinstance(coupling, (int, float)) else
                   [[scale*x for x in row] for row in coupling])
    return m


def calculation(model, order, solver="auto", **limits):
    c = glc.nlce(model, order=order, solver=solver, ground_state=True, limits=limits)
    c.add_expectation({k: glc.spin(k) for k in "xyz"})
    c.add_covariances()
    return c


def same(a, b, tol=2e-10):
    for ra, rb in zip(a["increments"], b["increments"], strict=True):
        for x, y in zip(ra, rb, strict=True):
            assert (x["quantity"], x["a"], x["b"], x["delta"]) == (
                y["quantity"], y["a"], y["b"], y["delta"])
            assert complex(*x["values"][0]) == pytest.approx(complex(*y["values"][0]),
                                                             rel=tol, abs=tol)
    for x, y in zip(a["plan"]["orders"], b["plan"]["orders"], strict=True):
        assert x.get("min_cluster_gap") == pytest.approx(y.get("min_cluster_gap"), rel=tol, abs=tol)


def test_optional_build_and_thermal_rejection():
    m = chain()
    assert isinstance(glc.has_xdiag, bool)
    with pytest.raises(ValueError, match="ground_state"):
        glc.nlce(m, order=1, betas=[0], solver="xdiag")
    raw = glc.nlce(m, order=1, betas=[0]).request()
    raw["expansion"]["solver"] = "xdiag"
    with pytest.raises((ValueError, RuntimeError), match="ground_state"):
        glc.run(raw)
    thermal = glc.nlce(m, order=4, betas=[0, 1]).run()
    assert thermal["solver"] == "full_ed"
    c = calculation(m, 5, "xdiag")
    assert c.request()["expansion"]["solver"] == "xdiag"
    if not glc.has_xdiag:
        with pytest.raises((ValueError, RuntimeError), match="GLC_WITH_XDIAG"):
            c.run()
        assert calculation(m, 7).run()["solver"] == "ground_ed"


@pytest.mark.parametrize("solver,limit", [("ed", 4), ("auto", 0), ("auto", -1),
                                           ("auto", True), ("auto", 3.5)])
def test_iteration_limit_validation(solver, limit):
    with pytest.raises((ValueError, TypeError, RuntimeError), match="iterations|integer"):
        calculation(chain(), 1, solver, nlce_max_iterations=limit).run()


@requires_xdiag
def test_mixed_selection_and_roundtrip(tmp_path):
    m = chain()
    dense = calculation(m, 7, "ed").run()
    plan = calculation(m, 7).plan()
    assert plan["solver"] == "ground_auto"
    assert [x["xdiag_candidates"] for x in plan.orders] == [0]*6+[1]
    auto = calculation(m, 7).run()
    forced = calculation(m, 7, "xdiag").run()
    same(auto, dense)
    same(forced, dense)
    assert dense["solver"] == "ground_ed"
    assert auto["solver"] == forced["solver"] == "ground_xdiag"
    assert auto["iteration_precision_bits"] == 53
    assert [i["xdiag_solves"] for i in auto["plan"]["orders"]] == [0]*6+[1]
    assert [i["xdiag_solves"] for i in forced["plan"]["orders"]] == [0]*4+[1]*3
    for row in forced["plan"]["orders"][4:]:
        assert row["max_relative_residual"] <= 2e-12
        assert row["max_iterations"] > 0
        assert row["xdiag_blocks"] == [{"dimension": row["largest_dimension"], "count": 1}]
    path = tmp_path/"result.json"
    forced.save(path)
    loaded = glc.NLCEResult.load(path)
    same(loaded, dense)
    assert loaded["plan"] == forced["plan"]


@requires_xdiag
@pytest.mark.parametrize("scale", [1.e-22, 1., 1.e22])
def test_scale_invariance(scale):
    r = calculation(chain(scale), 6, "xdiag").run()
    dense = calculation(chain(), 6, "ed").run()
    assert r.energy.at_order(6)[0]/scale == pytest.approx(dense.energy.at_order(6)[0], abs=2e-13)
    assert r["plan"]["orders"][-1]["min_cluster_gap"]/scale == pytest.approx(
        dense["plan"]["orders"][-1]["min_cluster_gap"], abs=2e-12)
    assert r.covariance("x", "y", momentum=[.31]).at_order(6) == pytest.approx(
        dense.covariance("x", "y", momentum=[.31]).at_order(6), abs=2e-11)


@requires_xdiag
@pytest.mark.parametrize("spin,n", [(.5, 9), (1, 5), (1.5, 4)])
def test_all_magnetizations_and_both_parities(spin, n):
    m = chain(spin=spin, coupling=1, field=(0, 0, 3*spin+3))
    dense = calculation(m, n, "ed").run()
    reduced = calculation(m, n, "xdiag").run()
    same(reduced, dense)
    row = reduced["plan"]["orders"][-1]
    assert row["projected_solves"] and row["xdiag_blocks"] and row["dense_blocks"]
    assert reduced.expectation("z").at_order(n)[0] == pytest.approx(spin)
    assert reduced.covariance("x", "y").at_order(n)[0] == pytest.approx(.5j*spin)


@requires_xdiag
@pytest.mark.parametrize("enabled", [True, False])
def test_ordered_pairs_odd_ground_sector_and_copied_components(enabled):
    # Even AFM ring. The unique ground level is odd under a one-site
    # translation for six spins. Other magnetizations occur twice.
    m = glc.model()
    sites = [m.add_spin(.5, [j/6]) for j in range(6)]
    for j in range(6):
        m.add_exchange(sites[j], sites[(j+1) % 6], [0], 1.)
    def solve(solver):
        c = glc.nlce(m, order=1, expansion=glc.cells(), solver=solver, ground_state=True,
                    limits=dict(nlce_automorphisms=enabled))
        c.add_expectation("z", glc.spin("z"))
        c.add_covariances()
        return c.run()
    dense = solve("ed")
    r = solve("xdiag")
    same(r, dense)
    if enabled:
        assert r["plan"]["orders"][0]["reused_states"] > 0
    else:
        assert r["plan"]["orders"][0]["xdiag_blocks"]


@requires_xdiag
@pytest.mark.parametrize("blocks", [False, True])
@pytest.mark.parametrize("spectators", [0, 3])
def test_triangle_multiplicity(blocks, spectators):
    m = glc.model(field=[0, 0, .4])
    sites = [m.add_spin(.5, [j/6]) for j in range(3+spectators)]
    # Adding a decoupled, singly polarized spectator chain puts the same
    # ground doublet inside a 64-dimensional unsplit iterative problem.
    edges = [(0, 1), (1, 2), (2, 0)] + ([(3, 4), (4, 5)] if spectators else [])
    for i, j in edges:
        m.add_exchange(sites[i], sites[j], [0], 1.)
    for solver in ("xdiag", "ed"):
        c = glc.nlce(m, ground_state=True, expansion=glc.cells(), order=1, solver=solver,
                    limits=dict(sector_blocks=blocks))
        with pytest.raises((ValueError, RuntimeError), match="degenerate or unresolved"):
            c.run()


@requires_xdiag
def test_susceptibility_stays_dense():
    c = calculation(chain(), 7)
    c.add_susceptibility("z")
    assert c.run()["solver"] == "ground_ed"
    raw = c.request()
    raw.setdefault("limits", {})["nlce_max_iterations"] = 200
    with pytest.raises((ValueError, RuntimeError), match="static susceptibility"):
        glc.run(raw)
    c = calculation(chain(), 7, "xdiag")
    c.add_susceptibility("z")
    with pytest.raises((ValueError, RuntimeError), match="static susceptibility"):
        c.run()


@requires_xdiag
def test_workspace_and_failure_guards():
    m = chain()
    budget = 2_000_000
    c = calculation(m, 8, max_local_workspace_bytes=budget)
    assert c.plan().orders[-1]["workspace_bound_bytes"] < budget
    r = c.run()
    assert r["plan"]["peak_batch_estimate_bytes"] <= budget
    assert r["plan"]["orders"][-1]["xdiag_blocks"]
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        calculation(m, 8, "ed", max_local_workspace_bytes=budget).run()
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        calculation(m, 8, "xdiag", max_local_workspace_bytes=50000).run()
    with pytest.raises((ValueError, RuntimeError), match="max_states"):
        calculation(m, 8, "xdiag", max_states=255).run()
    # Exercise a deliberately exhausted iteration budget. Never take a partial Ritz result.
    with pytest.raises((ValueError, RuntimeError), match="did not converge"):
        calculation(m, 5, "xdiag", nlce_max_iterations=1).run()
    with pytest.raises((ValueError, RuntimeError), match="did not converge"):
        calculation(m, 8, max_local_workspace_bytes=budget, nlce_max_iterations=1).run()
    retry = calculation(m, 7, nlce_max_iterations=1).run()
    assert retry["plan"]["orders"][-1]["dense_retries"] == 1
    same(retry, calculation(m, 7, "ed").run())


@requires_xdiag
def test_cli_retry_is_valid_json(tmp_path):
    binary = os.getenv("GLC_TEST_BINARY")
    if not binary:
        pytest.skip("CLI path not set")
    request = calculation(chain(), 7, nlce_max_iterations=1).request()
    path = tmp_path/"ground.json"
    path.write_text(json.dumps(glc.native_input(request)))
    run = subprocess.run([binary, "run", str(path)], capture_output=True, text=True, check=True)
    assert json.loads(run.stdout)["plan"]["orders"][-1]["dense_retries"] == 1


@requires_xdiag
@pytest.mark.parametrize("seed", [13, 39, 57])
@pytest.mark.parametrize("backend", ["spin", "local"])
def test_mixed_finite_cluster_glc_ed(seed, backend):
    """Independent unreduced eigensystem, including complex form factors."""
    np = pytest.importorskip("numpy")
    ed = pytest.importorskip("glc_ed")
    from glc_ed.bridge import from_glc

    rng = np.random.default_rng(seed)
    m = glc.model(field=[.4, .3, .8], mu_b=1.3)
    sites = [m.add_spin(s, [i/5], g=(np.eye(3)+.2*rng.normal(size=(3, 3))).tolist())
             for i, s in enumerate([.5, 1, .5, .5, .5])]
    for i in range(5):
        m.add_exchange(sites[i], sites[(i+1) % 5], [0], rng.normal(size=(3, 3)).tolist())
    finite = ed.system(from_glc(m).finite_cluster([1], periodic=False))
    e, v = np.linalg.eigh(finite.h)
    p = v[:, 0]
    c = glc.nlce(m, order=1, solver="xdiag", expansion=glc.cells(),
                ground_state=True, backend=backend)
    c.add_expectation({"z": glc.moment("z"), "x": glc.spin("x")})
    c.add_covariances()
    r = c.run()
    row = r["plan"]["orders"][0]
    assert row["xdiag_blocks"] == [{"dimension": 48, "count": 1}]
    assert row["min_cluster_gap"] == pytest.approx(e[1]-e[0], abs=5e-13)
    assert r.energy_per_cell.at_order(1)[0] == pytest.approx(e[0], abs=5e-13)
    q = [.37]
    images = {}
    for name, direction in [("z", [0, 0, 1]), ("x", [1, 0, 0])]:
        a = finite.probe(direction, moment=(name == "z"))
        assert r.expectation(name, per="cell").at_order(1)[0] == pytest.approx(
            np.vdot(p, a@p), abs=5e-12)
        w = finite.probe(direction, moment=(name == "z"), momentum=q)@p
        images[name] = w-p*np.vdot(p, w)
    for a in images:
        for b in images:
            got = r.covariance(a, b, momentum=q, per="cell").at_order(1)[0]
            assert got == pytest.approx(np.vdot(images[a], images[b]), abs=2e-11)


@requires_xdiag
def test_general_local_spaces():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(407)
    m = glc.model()
    sites, probes = [], []
    for i, d in enumerate((2, 3, 4)):
        t = rng.normal(size=(d, d))+1j*rng.normal(size=(d, d))
        sites.append(m.add_local(np.diag(np.arange(d)).tolist(),
                                 {"u": t.tolist(), "v": t.conj().T.tolist()}, position=[i/3]))
        probes.append((t+t.conj().T).tolist())
    for a, b in zip(sites, sites[1:]):
        m.add_product(a, "u", b, "v", [0], coefficient=.15j)
        m.add_product(b, "u", a, "v", [0], coefficient=-.15j)

    def solve(solver):
        c = glc.nlce(m, order=1, expansion=glc.cells(), solver=solver, ground_state=True)
        c.add_expectation("op", glc.onsite(probes))
        c.add_covariances()
        return c.run()

    r = solve("xdiag")
    assert r["solver"] == "ground_xdiag"
    same(r, solve("ed"))


@requires_xdiag
def test_composite_site():
    u = glc.block()
    i, j = u.add_spin(.5), u.add_spin(.5, position=[.4])
    u.add_exchange(i, j, 1.)
    m = glc.model(field=[0, .1, .2])
    a = m.add_site(u)
    m.add_exchange(a[j], a[i], [1], exchange)
    r = calculation(m, 3, "xdiag").run()
    assert r["solver"] == "ground_xdiag"
    same(r, calculation(m, 3, "ed").run())


@requires_xdiag
@pytest.mark.parametrize("labels", [False, True])
def test_reuse_iterative_sectors(labels):
    # Spin reversal sends M to -M. Unequal couplings remove spatial symmetry.
    m = glc.model()
    sites = [m.add_spin(.5, [j/8]) for j in range(8)]
    for j in range(8):
        m.add_exchange(sites[j], sites[(j+1) % 8], [0], 1.+.013*j)

    def solve(solver, pair):
        c = glc.nlce(m, order=1, expansion=glc.cells(), solver=solver, ground_state=True,
                    limits=dict(nlce_pair_sectors=pair))
        if labels:
            c.add_expectation("z", glc.spin("z"))
        else:
            c.add_expectation("x", glc.spin("x"))
            c.add_covariances()
        return c.run()

    r = solve("xdiag", True)
    row = r["plan"]["orders"][0]
    assert row["reused_states"] and row["xdiag_blocks"]
    assert bool(row["label_solves"]) == labels
    same(r, solve("ed", False))


@requires_xdiag
def test_concurrent_unequal_bonds():
    if not glc.has_openmp:
        pytest.skip("requires OpenMP")
    m = glc.model(field=[.19, .26, 3.])
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], exchange)
    m.add_exchange(b, a, [1], .4)

    def solve(solver, threads):
        c = calculation(m, 6, solver, nlce_graphs=False)
        return c.run(threads=threads)
    same(solve("xdiag", 3), solve("ed", 1))


@requires_xdiag
def test_long_open_chain_fermion_control():
    """Validate all 14 orders without constructing the many-body reference."""
    np = pytest.importorskip("numpy")
    m = chain(coupling=[[1., 0, 0], [0, 0, 0], [0, 0, 0]], field=(0, 0, .9))
    c = glc.nlce(m, order=14, ground_state=True, limits={"max_local_workspace_bytes": 64*2**20})
    c.add_expectation("z", glc.spin("z"))
    r = c.run(threads=1)
    assert r["plan"]["orders"][-1]["xdiag_blocks"]
    previous = np.zeros(2)
    for size, row in enumerate(r["plan"]["orders"], 1):
        # Open Jordan-Wigner chain. The singular values are the mode
        # energies. Differentiate their sum with respect to the field.
        u, d, vt = np.linalg.svd(.9*np.eye(size)+np.diag(np.full(size-1, .5), 1))
        finite = np.array([-d.sum(), np.trace(u@vt)])/2
        # In one dimension the site partial sum is P(size)-P(size-1).
        got = [r.energy.at_order(size)[0], r.expectation("z").at_order(size)[0]]
        np.testing.assert_allclose(got, finite-previous, rtol=0., atol=5e-11)
        assert row["min_cluster_gap"] == pytest.approx(d[-1], abs=2e-12)
        previous = finite


@requires_xdiag
@pytest.mark.parametrize("splitting", [1e-14, 1e-7])
def test_uncertainty_floor_on_split_doublet(splitting):
    # An independent weakly split spin and four polarized spins. The
    # absolute gap is known even when the relative gap is unresolved.
    m = glc.model()
    for i in range(5):
        m.add_spin(.5, [i/5], field=[splitting, 0, 0] if i == 0 else [.03, .13, i])
    c = glc.nlce(m, order=1, ground_state=True, solver="xdiag", expansion=glc.cells(),
                limits=dict(sector_blocks=False))
    if splitting < 1e-12:
        with pytest.raises((ValueError, RuntimeError), match="degenerate or unresolved"):
            c.run()
    else:
        assert c.run()["plan"]["orders"][0]["min_cluster_gap"] == pytest.approx(
            splitting, abs=1e-14)


@requires_xdiag
@pytest.mark.parametrize("same_probe", [True, False])
def test_iterative_repeated_graph_weights(same_probe):
    model = glc.model(field=[.5, .4, 2.])
    for offset in (0., .372):
        a = model.add_spin(.5, [offset])
        model.add_exchange(a, a, [1], exchange)

    def run(solver, **limits):
        c = glc.nlce(model, order=7, symmetry=False, solver=solver,
                    ground_state=True, limits=limits)
        c.add_expectation("y", glc.spin("y", weights=[1., 1. if same_probe else -.4]))
        return c.run()

    result = run("xdiag")
    row = result["plan"]["orders"][-1]
    assert row["translated"] == 2 and row["xdiag_solves"] == 1
    assert row["weights"] == (1 if same_probe else 2)
    same(result, run("ed", nlce_graphs=False))
    same(result, run("xdiag", nlce_weight_reuse=False))


@requires_xdiag
@pytest.mark.parametrize("cache_bytes", [0, 2**20])
def test_factored_block_xdiag_and_dense(cache_bytes):
    # Two three-level spins on each site give an 81-state pair. Reversed
    # anisotropic links and their probes must have matching endpoint order.
    u = glc.block()
    a, b = u.add_spin(1), u.add_spin(1, position=[.25])
    u.add_exchange(a, b, .13)
    m = glc.model(field=[.31, -.4, 2.9])
    x, y = m.add_site(u), m.add_site(u, [.5])
    v = m.add_exchange(y[a], x[b], [0], exchange)

    def solve(solver, budget):
        c = glc.nlce(m, order=2, solver=solver, ground_state=True,
                    limits={"kernel_cache_bytes": budget})
        c.add_expectation("v", glc.bond_energy([v]))
        c.add_covariances()
        return c.run()

    r = solve("xdiag", cache_bytes)
    assert r["solver"] == "ground_xdiag"
    assert r["plan"]["factored_operators"] > 0
    assert bool(r["plan"]["operator_cache_bytes"]) == bool(cache_bytes)
    same(r, solve("ed", 2**20))


@requires_xdiag
@pytest.mark.parametrize("cache_bytes", [0, 2**20])
def test_xdiag_scale_after_factor_cancellation(cache_bytes):
    # The local factors can be arbitrarily large while the physical gap
    # stays fixed. Only the summed action sets the iterative residual scale.
    np = pytest.importorskip("numpy")
    m = glc.model()
    d = 9
    x = np.diag(np.ones(d-1), 1)
    x += x.T
    a, b = [m.add_local(np.diag(np.arange(d)).tolist(), {"x":x.tolist()}, position=[i/2])
            for i in range(2)]
    for coefficient in (2.**48, .125, -2.**48):
        m.add_product(a, "x", b, "x", [0], coefficient=coefficient)
    def solve(solver):
        return glc.nlce(m, order=1, expansion=glc.cells(), ground_state=True, solver=solver,
                       limits=dict(sector_blocks=False, kernel_cache_bytes=cache_bytes)).run()
    result = solve("xdiag")
    assert result["solver"] == "ground_xdiag"
    same(result, solve("ed"))
