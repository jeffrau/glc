"""Public state measurements on open NLCE clusters."""
import math

import pytest
import glc


def singlet():
    m = glc.model(glc.unit_cell([1]))
    a, b = m.add_spin(.5, [0]), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], 1)
    return m


def tfim(d, h):
    cell = glc.unit_cell(*[[int(i == j) for i in range(d)] for j in range(d)])
    cell.add_site([0]*d)
    m = glc.model(cell, spin=.5, field=[2*h, 0, 0])
    m.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
    return m


def test_entanglement_singlet_and_cuts(tmp_path):
    c = glc.nlce(singlet(), order=1, expansion=glc.cells(), ground_state=True)
    before = c.request()
    for x, target in [(0, 0), (.1, math.log(2)), (.5, math.log(2)), (1.5, math.log(2))]:
        result = glc.renyi_entropy(c, planes=[([1], x)], indices=[.5, 1, 1.00000001, 2, 10000])
        assert c.request() == before
        for alpha in result.indices:
            assert result.entropy(alpha).at_order(1) == pytest.approx([target], abs=2e-15)
        result.save(tmp_path / "cut.json")
        assert glc.NLCEEntanglement.load(tmp_path / "cut.json").to_dict() == result.to_dict()
        assert glc.run(result["input"]).entropy().values == result.entropy().values
    assert isinstance(glc.renyi_entropy(c, planes=[([1], 0)], plan_only=True), glc.NLCEPlan)


def test_cut_failures():
    plane = [([1], .25)]
    with pytest.raises(ValueError, match="ground_state"):
        glc.renyi_entropy(glc.nlce(singlet(), order=1, betas=[1]), planes=plane)
    c = glc.nlce(singlet(), order=2, ground_state=True)
    for indices in ([], [1, 1.], [True], [0], [-1], [math.inf]):
        with pytest.raises(ValueError, match="indices"):
            glc.renyi_entropy(c, planes=plane, indices=indices)
    with pytest.raises((ValueError, RuntimeError), match="degenerate"):
        glc.renyi_entropy(c, planes=plane)
    with pytest.raises((ValueError, RuntimeError), match="primitive"):
        glc.renyi_entropy(c, planes=[([2], .25)])
    c.add_expectation("x", glc.spin("x"))
    with pytest.raises(ValueError, match="measurements"):
        glc.renyi_entropy(c, planes=plane)


def test_product_ground_state():
    m = glc.model(glc.unit_cell([1]), field=[0, 0, 1])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
    c = glc.nlce(m, order=5, ground_state=True)
    r = glc.renyi_entropy(c, planes=[([1], .5)])
    assert r.entropy().values == ((0.,),)*5


def ed_modules():
    np = pytest.importorskip("numpy")
    ed = pytest.importorskip("glc_ed")
    from glc_ed.bridge import from_glc
    return np, ed, from_glc


def direct_entropy(finite, psi, part, alpha):
    # Independent reduced-density matrix in GLC-ED's big-endian basis.
    import numpy as np
    order = sorted(range(len(finite.dims)), key=lambda i: i not in part)
    m = psi.reshape(finite.dims).transpose(order).reshape(math.prod(finite.dims[i] for i in part), -1)
    rho = m @ m.conj().T if len(m) <= m.shape[1] else m.conj().T @ m
    p = np.linalg.eigvalsh(rho)
    p = p[p > 0]
    return -p@np.log(p) if alpha == 1 else np.log(sum(p**alpha))/(1-alpha)


def test_entanglement_en05_geometry():
    # Critical square TFIM. Independently sum cuts and remove all smaller
    # boxes by taking second differences in each side length.
    np, ed, bridge = ed_modules()
    m = tfim(2, 3.044)
    n = 6
    raw = {}
    for w in range(1, n+1):
        for h in range(1, n//w+1):
            graph = bridge(m).finite_cluster([w, h], periodic=False)
            f = ed.system(graph)
            psi = np.linalg.eigh(f.h)[1][:, 0]
            def entropy(part):
                return np.array([direct_entropy(f, psi, part, a) for a in (1, 2, 3)])
            xs = [{graph.index(0, [i, j]) for i in range(x) for j in range(h)} for x in range(1, w)]
            ys = [{graph.index(0, [i, j]) for i in range(w) for j in range(y)} for y in range(1, h)]
            v = np.zeros((2, 3))
            for x in xs:
                v[0] += entropy(x)
                for y in ys:
                    v[1] += (entropy(x & y)+entropy(x-y)-entropy(x)-entropy(y))/2
            raw[w, h] = v
    partial = np.zeros((n, 2, 3))
    for w, h in raw:
        for i, a in enumerate((1, -2, 1)):
            for j, b in enumerate((1, -2, 1)):
                partial[w*h-1:] += a*b*raw.get((w-i, h-j), 0)
    for graphs in (True, False):
        c = glc.nlce(m, expansion=glc.rectangles(), order=n, ground_state=True, solver="ed",
                     limits=dict(nlce_graphs=graphs), symmetry=graphs)
        for kind in range(2):
            cuts = [([1, 0], .5), ([0, 1], .5)][:kind+1]
            r = glc.renyi_entropy(c, planes=cuts, indices=[1, 2, 3])
            for i, alpha in enumerate(r.indices):
                np.testing.assert_allclose(np.ravel(r.entropy(alpha).values), partial[:, kind, i],
                                           atol=4e-13, rtol=0)


@pytest.mark.parametrize("scheme", [glc.sites(), glc.bonds(), glc.cells(), glc.rectangles()])
def test_mixed_dimension_cut(scheme):
    np, ed, bridge = ed_modules()
    m = glc.model(glc.unit_cell([1]), field=[.2, .7, -.1])
    a, b = m.add_spin(1, [0]), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], [[1, .2, 0], [0, .8, .3], [-.1, 0, .7]])
    f = ed.system(bridge(m).finite_cluster([1], periodic=False))
    psi = np.linalg.eigh(f.h)[1][:, 0]
    r = glc.renyi_entropy(glc.nlce(m, order=2, ground_state=True, expansion=scheme),
                         planes=[([1], .2)], indices=[.5, 1, 1.0000001, 2, 8])
    for alpha in r.indices:
        expected = direct_entropy(f, psi, {0}, 1 if abs(alpha-1) < 1e-6 else alpha)
        tol = 2e-8 if alpha == 1.0000001 else 1e-13
        assert r.entropy(alpha).at_order(2)[0] == pytest.approx(expected, abs=tol, rel=0)

@pytest.mark.skipif(not glc.has_xdiag, reason="optional XDiag disabled")
def test_ground_vector_xdiag():
    def calc(solver):
        c = glc.nlce(tfim(1, 1.7), order=6, ground_state=True, solver=solver,
                     limits={"sector_blocks": False, "nlce_automorphisms": False})
        return glc.renyi_entropy(c, planes=[([1], .5)], indices=[1, 2, 3])
    ed, iterative = calc("ed"), calc("xdiag")
    assert iterative["solver"] == "ground_xdiag"
    for alpha in ed.indices:
        for v, w in zip(ed.entropy(alpha).values, iterative.entropy(alpha).values):
            assert w == pytest.approx(v, abs=1e-10)


def test_cut_workspace_limit():
    c = glc.nlce(tfim(1, 2), order=3, ground_state=True,
                 limits={"max_local_workspace_bytes": 8192})
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        glc.renyi_entropy(c, planes=[([1], .5)])


@pytest.mark.parametrize("spin", [.5, 1, 1.5, 3])
@pytest.mark.parametrize("axis", [[1, 0, 0], [.2, -3, .7], [0, 0, -1], [0, 1, 0]])
def test_larmor(spin, axis, tmp_path):
    m = glc.model(field=[0, 0, 1])
    m.add_spin(spin)
    grid = [0, .123, -2, 4, .123]
    c = glc.quench_nlce(m, initial=glc.spin_product(axis), times=grid, order=1)
    c.add_expectation({k: glc.spin(k) for k in "xyz"})
    assert c.plan().orders[0]["largest_dimension"] == 2*spin+1
    r = c.run()
    assert r.times == tuple(grid)
    x, y, z = (a*spin/math.hypot(*axis) for a in axis)
    for k, t in enumerate(grid):
        expected = (x*math.cos(t)+y*math.sin(t), y*math.cos(t)-x*math.sin(t), z)
        for name, value in zip("xyz", expected):
            assert r.expectation(name).at_order(1)[k] == pytest.approx(value, abs=1e-14)
    assert r.energy.at_order(1) == pytest.approx([-z]*len(grid), abs=1e-14)
    r.save(tmp_path / "q.json")
    assert glc.Result.load(tmp_path / "q.json").to_dict() == r.to_dict()
    assert glc.run(r["input"]).expectation("x").values == r.expectation("x").values


@pytest.mark.parametrize("d", [1, 2, 3])
def test_ne006_ising_star(d):
    # Pauli convention, H=-sum ZZ. Only the 2d incident links matter.
    m = tfim(d, 0)
    times = (0., .07, .177, .4, .6, 1.12)
    order = 2*d+1
    c = glc.quench_nlce(m, initial=glc.spin_product([1, 0, 0]), times=times, order=order)
    c.add_expectation("x", glc.spin("x"))
    r = c.run(threads=2 if glc.has_openmp else 1)
    v = r.expectation("x")
    for n in range(1, order+1):
        target = [.5*sum(math.comb(2*d, k)*(math.cos(2*t)-1)**k for k in range(n))
                  for t in times]
        assert v.at_order(n) == pytest.approx(target, rel=0, abs=4e-13)
    assert v.at_order(order) == pytest.approx([.5*math.cos(2*t)**(2*d) for t in times], abs=1e-13)
    assert v.euler(start=1).times == times
    assert v.wynn().times == times


@pytest.mark.parametrize("h", [.5, 1, 2])
@pytest.mark.parametrize("axis", [[1, 0, 0], [0, 0, 1]])
def test_ne009_open_chain(h, axis):
    # 1D rectangle sum through n is the extensive open n minus open n-1 answer.
    np, ed, bridge = ed_modules()
    m = tfim(1, h)
    ts = [0., .05, .3, 1., 2.7]
    n = 6
    c = glc.quench_nlce(m, initial=glc.spin_product(axis), times=ts,
                        expansion=glc.rectangles(), order=n)
    c.add_expectation("x", glc.spin("x"))
    r = c.run()
    previous = 0
    for k in range(1, n+1):
        f = ed.system(bridge(m).finite_cluster([k], periodic=False))
        e, v = np.linalg.eigh(f.h)
        init = np.ones(f.size)/math.sqrt(f.size) if axis[0] else np.eye(f.size)[0]
        psi = v @ (np.exp(-1j*np.outer(e, ts)) * (v.conj().T @ init)[:, None])
        x = f.probe([1, 0, 0])
        total = np.sum(psi.conj() * (x @ psi), axis=0).real
        np.testing.assert_allclose(r.expectation("x").at_order(k), total-previous, atol=6e-14, rtol=0)
        previous = total


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("scheme", [glc.sites(), glc.bonds(), glc.cells(), glc.rectangles()])
def test_prepared_triangle(diagonal, scheme):
    # Hamiltonian isomorphisms map a site or link to different initial
    # kets. Complex matrices and mixed spins stress product ordering.
    np, ed, bridge = ed_modules()
    rng = np.random.default_rng(71)
    m = glc.model(field=[.37, -.4, .2])
    sites = [m.add_spin(s, [x]) for s, x in zip([.5, 1., .5], [0, .2, .5])]
    links = [m.add_exchange(sites[i], sites[(i+1)%3], [0], rng.normal(size=(3, 3)).tolist())
             for i in range(3)]
    f = ed.system(bridge(m).finite_cluster([1], periodic=False))
    kets = [rng.normal(size=d)+1j*rng.normal(size=d) for d in f.dims]
    kets = [v/np.linalg.norm(v) for v in kets]
    init = np.kron(np.kron(*kets[:2]), kets[2])
    grid = [.7, .3, 0., -.02]
    e, u = np.linalg.eigh(f.h)
    amp = u.conj().T @ init
    if diagonal:
        states = [u @ np.diag(abs(amp)**2) @ u.conj().T]
    else:
        states = []
        for t in grid:
            psi = u @ (amp*np.exp(-1j*t*e))
            states.append(np.outer(psi, psi.conj()))
    expected = [f.h, f.probe([0, 1, 0]), f.exchange(0, 1, np.eye(3))]
    n = 1 if scheme.kind in ("cells", "rectangles") else 3
    for enable in (True, False):
        fn, kw = (glc.diagonal_ensemble_nlce, {}) if diagonal else (glc.quench_nlce, dict(times=grid))
        c = fn(m, initial=glc.product_state(kets), order=n, expansion=scheme, **kw,
               limits=dict(nlce_graphs=enable, sector_blocks=enable))
        c.add_expectation({"y": glc.spin("y"), "bond": glc.bond_operator(links[0].bond, 1)})
        r = c.run()
        for op, row in zip(expected, [r.energy, r.expectation("y"), r.expectation("bond")]):
            values = [np.trace(rho @ op).real/3 for rho in states]
            np.testing.assert_allclose(row.at_order(n), values, atol=2e-13, rtol=0)


@pytest.mark.parametrize("blocks", [True, False])
@pytest.mark.parametrize("axis", [[1, 0, 0], [0, 1, 0], [1, 2, -3]])
def test_coherent_degenerate_triplet(blocks, axis, tmp_path):
    # A fully polarized dimer lies entirely inside one degenerate triplet,
    # including coherences between distinct total Sz and parity sectors.
    m = singlet()
    c = glc.diagonal_ensemble_nlce(m, order=2, initial=glc.spin_product(axis),
                                   limits={"sector_blocks": blocks})
    c.add_expectation({k: glc.spin(k) for k in "xyz"})
    r = c.run()
    assert r.energy.at_order(2) == pytest.approx([.125])
    for k, a in zip("xyz", axis):
        assert r.expectation(k).at_order(2) == pytest.approx([.5*a/math.hypot(*axis)], abs=1e-15)
    r.save(tmp_path / "dephased.json")
    assert glc.DiagonalEnsembleResult.load(tmp_path / "dephased.json").to_dict() == r.to_dict()


def test_ensemble_local_complex_and_resolution():
    m = glc.model()
    y = [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]]
    a = m.add_local([[0, 0, 0], [0, 1.e-10, 0], [0, 0, 3]], {"y": y})
    init = glc.product_state([[.5, .5j, math.sqrt(.5)]])
    for tol, expected in [(None, 0.), (0., 0.), (2e-10, .5)]:
        c = glc.diagonal_ensemble_nlce(m, order=1, initial=init, energy_tolerance=tol)
        c.add_expectation("y", glc.operator(a, "y"))
        r = c.run()
        with pytest.raises(ValueError, match="cell"):
            r.expectation("y")
        assert r.expectation("y", per="cell").at_order(1) == pytest.approx([expected])
    c = glc.quench_nlce(m, order=1, initial=init, times=[0, 1.e10])
    c.add_expectation("y", glc.operator(a, "y"))
    assert c.run().expectation("y", per="cell").at_order(1) == pytest.approx([.5, .5*math.cos(1)])


def test_block_and_crossing_cut():
    b = glc.block()
    i, j = b.add_spin(.5), b.add_spin(.5, position=[.4])
    b.add_exchange(i, j, 1)
    m = glc.model()
    m.add_site(b)
    with pytest.raises((ValueError, RuntimeError), match="splits"):
        glc.renyi_entropy(glc.nlce(m, order=1, ground_state=True), planes=[([1], .2)])
    c = glc.quench_nlce(m, order=1, times=[0, math.pi],
                        initial=glc.spin_product([[0, 0, 1], [0, 0, -1]]))
    c.add_expectation("z", glc.spin("z", weights=[1, -1]))
    assert c.run().expectation("z").at_order(1) == pytest.approx([.5, -.5], abs=1e-15)


def test_preparation_guards():
    m = tfim(1, 1)
    with pytest.raises(ValueError):
        glc.spin_product([0, 0, 0])
    with pytest.raises(ValueError):
        glc.product_state([[0, 1.1]])
    init = glc.spin_product([0, 0, 1])
    for times in ([float("nan")], [], [False]):
        with pytest.raises(ValueError):
            glc.quench_nlce(m, order=1, initial=init, times=times)
    with pytest.raises(ValueError):
        glc.quench_nlce(m, order=1, initial=glc.product_state([[1, 0, 0]]), times=[0])
    with pytest.raises(ValueError):
        glc.diagonal_ensemble_nlce(m, order=1, initial=init, energy_tolerance=-.1)
    c = glc.quench_nlce(m, order=3, initial=init, times=[.1])
    bad = c.request()
    bad["expansion"]["state"]["initial"][0][0][0] = .3
    with pytest.raises((ValueError, RuntimeError), match="normalized"):
        glc.run(bad)
    c.add_observable("m", glc.spin("x"))
    with pytest.raises(ValueError, match="add_expectation"):
        c.run()


@pytest.mark.parametrize("scheme,n", [(glc.rectangles(), 6), (glc.sites(), 4),
                                      (glc.bonds(), 4), (glc.cells(), 4)])
def test_krylov_complex_restarts(scheme, n):
    np, _, _ = ed_modules()
    m = glc.model(field=[.2, .3, .7])
    a = m.add_spin(.5)
    link = m.add_exchange(a, a, [1], [[.2, .6, 0], [0, -.2, .4], [.3, -.1, .5]])
    times = [0., .25, 1.5, .3, -.4, -.4, .2]

    def run(solver, **kw):
        c = glc.quench_nlce(m, order=n, initial=glc.spin_product([1, -2, .5]),
                           times=times, expansion=scheme, solver=solver, **kw)
        c.add_expectation({"y": glc.spin("y"), "exchange": glc.bond_operator(link.bond, 1)})
        return c.run(threads=2 if glc.has_openmp else 1)

    ed = run("ed")
    k = run("krylov", krylov_dimension=8)
    assert k["solver"] == "krylov"
    assert k["krylov"]["max_steps_used"] > 2
    assert k["krylov"]["max_vectors_used"] == 8
    for name in ("y", "exchange"):
        np.testing.assert_allclose(k.expectation(name).increments, ed.expectation(name).increments,
                                   atol=8e-13, rtol=0)
    np.testing.assert_allclose(k.energy.values, ed.energy.values, atol=5e-13, rtol=0)
    assert k.expectation("y").at_order(n)[4] == k.expectation("y").at_order(n)[5]


def test_krylov_guards_and_scaling():
    args = dict(model=tfim(1, .61), initial=glc.spin_product([0, 1, 0]), times=[2.],
                order=8, solver="krylov", expansion=glc.rectangles())
    for opts in [dict(krylov_dimension=1), dict(max_steps=0), dict(tolerance=0),
                 dict(tolerance=math.inf), dict(solver="ed", tolerance=1.e-6)]:
        with pytest.raises(ValueError):
            glc.quench_nlce(**(args | opts))
    small = glc.quench_nlce(**args, krylov_dimension=3, max_steps=1)
    with pytest.raises((ValueError, RuntimeError), match="max_steps"):
        small.run()
    budget = {"max_local_workspace_bytes": 800000}
    dense = glc.quench_nlce(**(args | dict(solver="ed")), limits=budget)
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        dense.run()
    c = glc.quench_nlce(**args, limits=budget)
    c.add_expectation("q", glc.spin("x"))
    r = c.run()
    assert r.plan.orders[-1]["workspace_bound_bytes"] < budget["max_local_workspace_bytes"]
    assert r.energy.at_order(8) == pytest.approx([0], abs=2e-14)
    assert r["krylov"]["max_steps_used"] > 1
    bad = glc.nlce(args["model"], order=1, temperatures=[1]).request()
    bad["expansion"]["solver"] = "krylov"
    with pytest.raises((ValueError, RuntimeError), match="quench"):
        glc.run(bad)


def test_stationary_and_diagonal_hamiltonians():
    for h in (0., .8):
        m = glc.model(field=[0, 0, h])
        m.add_spin(.5)
        for axis in ([0, 0, 1], [1, 0, 0]):
            c = glc.quench_nlce(m, order=1, solver="krylov", initial=glc.spin_product(axis),
                               times=[.5, 0., -1., 1.5])
            c.add_expectation("x", glc.spin("x"))
            r = c.run()
            assert r.expectation("x").at_order(1) == pytest.approx(
                [axis[0]*math.cos(h*t)/2 for t in r.times], abs=3e-15)


@pytest.mark.parametrize("delta", [1., 1.01])
def test_neel_dephasing(delta):
    # Rotate alternate sites by pi about x. The initial Neel state becomes
    # uniform up and Z_i Z_(i+2) is unchanged. With rectangles the zero J2
    # link introduces the probe without affecting the interval inventory.
    np, ed, bridge = ed_modules()
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[1, 0, 0], [0, -1, 0], [0, 0, -delta]])
    b = m.add_exchange(a, a, [2], 0)
    c = glc.diagonal_ensemble_nlce(m, order=7, initial=glc.spin_product([0, 0, 1]),
                                   expansion=glc.rectangles())
    c.add_expectation("zz", glc.bond_operator(b.bond, [[0, 0, 0], [0, 0, 0], [0, 0, 4]]))
    r = c.run()
    assert r.expectation("zz").wynn(cycles=1).times is None

    # Separate unrotated ED in a different basis. Dephase the density
    # matrix by an energy-difference mask, then take its expectation.
    u = glc.model()
    site = u.add_spin(.5)
    u.add_exchange(site, site, [1], [[1, 0, 0], [0, 1, 0], [0, 0, delta]])
    previous = 0.
    for n in range(1, 8):
        f = ed.system(bridge(u).finite_cluster([n], periodic=False))
        e, v = np.linalg.eigh(f.h)
        initial = int("01"*(n//2)+"0"*(n%2), 2)
        rho = np.outer(v[initial, :].conj(), v[initial, :])
        rho[abs(e[:, None]-e) > 1e-11] = 0
        weights = np.diag(v @ rho @ v.conj().T).real
        z = 1-2*((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
        total = weights @ np.sum(z[:, 2:]*z[:, :-2], axis=1)
        assert r.expectation("zz").at_order(n)[0] == pytest.approx(total-previous, abs=2e-13)
        previous = total


@pytest.mark.parametrize("solver", ["ed", "krylov"])
def test_asymmetric_preparation_on_units(solver):
    # The Hamiltonian has a one-site period. A and B are initialized
    # differently, so rotating a link into the next one changes its ket.
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    for i, j, delta in [(a, b, 0), (b, a, 1)]:
        m.add_exchange(i, j, [delta], [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
    times = [.17, 0, -.9]
    for graphs in (True, False):
        c = glc.quench_nlce(m, initial=glc.spin_product([[1, 0, 0], [0, 0, 1]]), times=times,
                           order=2, expansion=glc.units([[a, b], [b, a.at([1])]]), solver=solver,
                           limits={"nlce_graphs": graphs})
        c.add_expectation({"x": glc.spin("x", site=a), "y": glc.spin("y", site=a),
                           "z": glc.spin("z", site=b)})
        r = c.run()
        for name, expected in [("x", [.5*math.cos(4*t) for t in times]),
                               ("y", [-.5*math.sin(4*t) for t in times]), ("z", [.5]*3)]:
            assert r.expectation(name, per="cell").at_order(2) == pytest.approx(expected, abs=3e-14)


def test_dephasing_near_ties_fail_closed():
    m = glc.model()
    m.add_local([[0, 0, 0], [0, .9, 0], [0, 0, 1.8]], {})
    c = glc.diagonal_ensemble_nlce(m, order=1, initial=glc.product_state([[1, 0, 0]]),
                                   energy_tolerance=1)
    with pytest.raises((ValueError, RuntimeError), match="ambiguous energy multiplet"):
        c.run()


def test_quench_rectangle_transverse_ladder():
    np, ed, bridge = ed_modules()
    m = tfim(2, .73)
    times = [0., .15, -.33]
    c = glc.quench_nlce(m, initial=glc.spin_product([0, 0, 1]), times=times,
                       order=6, expansion=glc.rectangles(), solver="krylov")
    c.add_expectation("x", glc.spin("x"))
    r = c.run()
    # At area six the new shapes are 1x6, 6x1, 2x3 and 3x2.
    def total(w, h):
        f = ed.system(bridge(m).finite_cluster([w, h], periodic=False))
        e, u = np.linalg.eigh(f.h)
        v = u @ (np.exp(-1j*np.outer(e, times)) * u[0].conj()[:, None])
        return np.sum(v.conj() * (f.probe([1, 0, 0]) @ v), axis=0).real
    line = total(6, 1) - 2*total(5, 1) + total(4, 1)
    ladder = (total(3, 2)-2*total(2, 2)+total(1, 2)
              -2*(total(3, 1)-2*total(2, 1)+total(1, 1)))
    np.testing.assert_allclose(r.expectation("x").increments[-1], 2*(line+ladder),
                               atol=1e-13, rtol=0)


def test_state_exports_and_series_boundary():
    import glc.experimental as legacy

    for name in ("spin_product", "product_state", "quench_nlce", "diagonal_ensemble_nlce",
                 "QuenchResult", "DiagonalEnsembleResult", "NLCEEntanglement"):
        assert getattr(legacy, name) is getattr(glc, name)
    ground = glc.nlce(singlet(), order=1, expansion=glc.cells(), ground_state=True)
    cuts = dict(planes=[([1], .25)], indices=[1, 2])
    old = legacy.renyi_entropy(ground, **cuts)
    assert isinstance(old, glc.NLCEEntanglement)
    assert old["increments"] == glc.renyi_entropy(ground, **cuts)["increments"]
    with pytest.raises(TypeError, match="glc.nlce"):
        glc.renyi_entropy(glc.high_field(tfim(1, 2), order=2), **cuts)


@pytest.mark.parametrize("plan", [False, True])
@pytest.mark.parametrize("kind", ["quench", "diagonal", "entropy"])
def test_state_schema_and_pilot_replay(kind, plan, tmp_path):
    import json

    m = singlet()
    args = dict(order=1, expansion=glc.cells())
    if kind == "entropy":
        ground = glc.nlce(m, ground_state=True, **args)
        r = glc.renyi_entropy(ground, planes=[([1], .25)], indices=[1, 2], plan_only=plan)
        cls = glc.NLCEEntanglement
    else:
        initial = glc.product_state([[1, 0], [0, 1]])
        if kind == "quench":
            c = glc.quench_nlce(m, initial=initial, times=[0, .25], **args)
            cls = glc.QuenchResult
        else:
            c = glc.diagonal_ensemble_nlce(m, initial=initial, **args)
            cls = glc.DiagonalEnsembleResult
        c.add_expectation("mz", glc.spin("z", weights=[1, -1]))
        r = c.plan() if plan else c.run()
    if plan:
        cls = glc.NLCEPlan
    assert isinstance(r, cls)
    data = r.to_dict()
    assert "experimental" not in data
    assert data.pop("nlce_state_schema") == 1
    data.update(version="0.29.0", experimental="nlce_state_v1")
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(data))
    saved = glc.Result.load(path)
    assert isinstance(saved, cls)
    assert saved.to_dict() == cls.load(path).to_dict() == data
    replay = glc.run(saved["input"])
    assert isinstance(replay, cls)
    assert replay["nlce_state_schema"] == 1
    assert replay["plan"] == saved["plan"]
    if not plan:
        assert replay["increments"] == saved["increments"]


@pytest.mark.parametrize("real", [True, False])
def test_double_state_measurements(real):
    options = dict(order=1, expansion=glc.cells(), arithmetic="double",
                   limits=dict(thermal_real_arithmetic=real))
    m = singlet()
    c = glc.nlce(m, ground_state=True, solver="ed", **options)
    cut = glc.renyi_entropy(c, planes=[([1], .25)], indices=(1, 2))
    for alpha in cut.indices:
        assert cut.entropy(alpha).at_order(1) == pytest.approx([math.log(2)], abs=2e-14)
    for make, extra in [(glc.quench_nlce, {"times": [-.2, 0., 1.1]}),
                        (glc.diagonal_ensemble_nlce, {})]:
        # Superposition across equivalent components of the triplet.
        calc = make(m, initial=glc.spin_product([1, 2, 2]), **options, **extra)
        calc.add_expectation("y", glc.spin("y"))
        out = calc.run()
        assert out["precision_bits"] == 53
        assert out.expectation("y").at_order(1) == pytest.approx(
            [1/3]*len(extra.get("times", [0])), abs=2e-14, rel=0)


def test_double_resolution_and_krylov_guard():
    m = glc.model()
    m.add_local([[0, 0, 0], [0, 1e-14, 0], [0, 0, 3]], {})
    c = glc.nlce(m, order=1, arithmetic="double", ground_state=True,
                 limits={"sector_blocks": False})
    with pytest.raises((ValueError, RuntimeError), match="unresolved"):
        c.run()
    args = dict(order=1, times=[.1], initial=glc.spin_product([1, 0, 0]), solver="krylov")
    with pytest.raises(ValueError, match="Krylov"):
        glc.quench_nlce(singlet(), arithmetic="double", **args)
    with pytest.raises((ValueError, RuntimeError), match="Krylov"):
        glc.run(glc.quench_nlce(singlet(), **args).request(), arithmetic="double")
