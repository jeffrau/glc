"""Independent full-system and high-temperature controls for finite-temperature NLCE."""
import itertools
import math

import pytest
import glc

ed = pytest.importorskip("glc_ed")
np = pytest.importorskip("numpy")
from glc_ed.bridge import from_glc

grid = (0., .1, .77, 1.9, 5.)
wave = [.283, -.151]


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-13, rtol=2e-13)


def reference(h, ops, qops, beta):
    t = ed.thermal(h, beta, operators=ops)
    eq = ed.thermal(h, beta, operators=qops)
    e = np.linalg.eigvalsh(h)
    z = np.exp(-beta*(e-e[0]))
    p = z/z.sum()
    log_z = np.log(z.sum())-beta*e[0]
    values = [p@e, log_z, log_z+beta*(p@e), beta**2*(p@(e-(p@e))**2)]
    values.extend(t["mean", a] for a in ops)
    values.extend(t["susceptibility", a, b] for a, b in itertools.combinations_with_replacement(ops, 2))
    values.extend(eq["covariance", a, b] for a, b in itertools.product(qops, repeat=2))
    return values


def ground_reference(h, ops, qops):
    # Independent derivative of the normalized eigenvector. Use a linear
    # solve with the null direction lifted, without a sum over excited states.
    e, states = np.linalg.eigh(h)
    assert e[1]-e[0] > 1e-8
    p = states[:, 0]
    q = np.eye(len(p))-np.outer(p, p.conj())
    lifted = h-e[0]*np.eye(len(p))+np.outer(p, p.conj())
    values = [e[0]]
    values.extend(p.conj()@a@p for a in ops.values())
    for a, b in itertools.combinations_with_replacement(ops.values(), 2):
        dp = np.linalg.solve(lifted, q@b@p)
        values.append(2*np.real(p.conj()@a@dp))
    values.extend(np.vdot(a@p, q@b@p) for a, b in itertools.product(qops.values(), repeat=2))
    return [values]


def read(r, n, names, static, q=wave):
    rows = [r.energy_per_cell]
    if not r.ground_state:
        rows.extend([r.log_partition(per="cell"), r.entropy(per="cell"),
                     r.heat_capacity(per="cell")])
    rows.extend(r.expectation(a, per="cell") for a in names)
    rows.extend(r.susceptibility(a, b, per="cell")
                for a, b in itertools.combinations_with_replacement(names, 2))
    rows.extend(r.covariance(a, b, momentum=q, per="cell")
                for a, b in itertools.product(static, repeat=2))
    return np.array([x.at_order(n) for x in rows]).T


@pytest.mark.parametrize("seed", [11, 23, 37])
@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("ground,columns", [(False, None), (False, 5), (True, None)])
def test_anisotropic_finite_patch(seed, backend, ground, columns):
    """A skew open triangle. Compare all complete sums to an independent full trace."""
    rng = np.random.default_rng(seed)
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[.13, .22, -.41], mu_b=.73)
    sites = [m.add_spin(s, p, g=(np.eye(3)+rng.normal(size=(3, 3))*.3).tolist(),
                        field=[.3, 0, .2] if i == 1 else None)
             for i, (s, p) in enumerate(zip([.5, 1, .5], [[0, 0], [.3, .03], [.21, .4]]))]
    terms = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        terms.append(m.add_exchange(sites[i], sites[j], [0, 0], rng.normal(size=(3, 3)).tolist()))
    finite = ed.system(from_glc(m).finite_cluster([1, 1], periodic=False))
    ops = {"m": finite.probe([0, 1, 0], moment=True),
           "z": finite.probe([0, 0, 1], weights=[1, -.7, .2]),
           "v": finite.h-finite.onsite}
    qops = {"m": finite.probe([0, 1, 0], moment=True, momentum=wave),
            "z": finite.probe([0, 0, 1], weights=[1, -.7, .2], momentum=wave)}
    target = (ground_reference(finite.h, ops, qops) if ground else
              [reference(finite.h, ops, qops, b) for b in grid])
    for scheme, n in [(glc.sites(), 3), (glc.bonds(), 3), (glc.cells(), 1),
                      (glc.units([sites]), 1), (glc.rectangles(), 1)]:
        c = glc.nlce(m, expansion=scheme, order=n, betas=None if ground else grid,
                    ground_state=ground, backend=backend,
                    limits={} if columns is None else {"nlce_batch_columns": columns})
        probes = {"m": glc.moment("y"), "z": glc.spin("z", weights=[1, -.7, .2])}
        c.add_static_structure_factor(probes, momenta=[wave])
        c.add_observable(probes)
        c.add_observable("v", glc.bond_energy(terms))
        r = c.run()
        close(read(r, n, ops, qops), target)


@pytest.mark.parametrize("solver", ["auto", "cuda"])
@pytest.mark.parametrize("columns", [None, 3])
def test_independent_thermal_chain_prefix(columns, solver):
    """Open chain through five sites. Test every order and generic Fourier phases."""
    if solver == "cuda" and not glc.nlce_cuda_available():
        pytest.skip("CUDA device required")
    m = glc.model(field=[.18, -.25, .42])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[.9, .23, .1], [-.12, .8, .17], [.3, -.07, .4]])
    c = glc.nlce(m, order=5, betas=grid, dense_solver=solver,
                 arithmetic="double" if solver == "cuda" else None,
                 limits={} if columns is None else {"nlce_batch_columns": columns})
    c.add_observable({"y": glc.spin("y"), "z": glc.spin("z")})
    c.add_covariances()
    r = c.run()
    if solver == "cuda":
        assert all(row["cuda_blocks"] and row["cuda_routines"]["zgemm_transitions"]
                   for row in r.plan.orders)
    prev = 0
    series = {}
    for n in range(1, 6):
        finite = ed.system(from_glc(m).finite_cluster([n], periodic=False))
        ops = {a: finite.probe(d) for a, d in zip(("y", "z"), ([0, 1, 0], [0, 0, 1]))}
        qops = {a: finite.probe(d, momentum=[n*wave[0]])
                for a, d in zip(("y", "z"), ([0, 1, 0], [0, 0, 1]))}
        target = np.array([reference(finite.h, ops, qops, b) for b in grid])
        close(read(r, n, ops, qops, [wave[0]]), target-prev)
        prev = target
        series[n] = ed.thermal_series(finite.h, 4, operators=ops)
    high = glc.high_temperature(m, order=4)
    high.add_observable({"y": glc.spin("y"), "z": glc.spin("z")})
    h = high.run()
    for key, expected in [("log_z", h.log_partition()), ("energy", h.energy),
                          (("mean", "y"), h.expectation("y")),
                          (("susceptibility", "y", "z"), h.susceptibility("y", "z"))]:
        close((series[5][key]-series[4][key])[:expected.order+1], expected.coefficients)


@pytest.mark.parametrize("ground,solver", [(False, "auto"), (True, "auto"), (False, "cuda")])
def test_matrix_sites_adjoint_products(ground, solver):
    if solver == "cuda" and not glc.nlce_cuda_available():
        pytest.skip("CUDA device required")
    m = glc.model()
    h0 = np.diag([.2, .8])
    v = np.array([[.2, .1], [.1, -.2]])
    h1 = np.diag([1., -.1, .3])
    u = np.diag([1.], 1)
    w = np.diag([1., 2.], 1)
    a = m.add_local(h0.tolist(), {"u": u.tolist(), "v": u.T.tolist()}, v=v.tolist())
    b = m.add_local(h1.tolist(), {"u": w.tolist(), "v": w.T.tolist()}, position=[.2])
    m.add_product(a, "u", b, "v", [0], coefficient=.3j)
    m.add_product(b, "u", a, "v", [0], coefficient=-.3j)
    h = np.kron(h0+v, np.eye(3))+np.kron(np.eye(2), h1)
    h = h+.3j*(np.kron(u, w.T)-np.kron(u.T, w))
    ops = {"A": np.kron(u+u.T, np.eye(3))+np.kron(np.eye(2), w+w.T)}
    target = ground_reference(h, ops, {}) if ground else [reference(h, ops, {}, beta) for beta in grid]
    for scheme, n in [(glc.bonds(), 1), (glc.sites(), 2), (glc.cells(), 1)]:
        c = glc.nlce(m, order=n, expansion=scheme, betas=None if ground else grid,
                     ground_state=ground, dense_solver=solver,
                     arithmetic="double" if solver == "cuda" else None)
        c.add_observable("A", glc.onsite([(u+u.T).tolist(), (w+w.T).tolist()]))
        r = c.run()
        if solver == "cuda":
            assert r.plan.orders[-1]["cuda_routines"]["zgemm_transitions"]
        close(read(r, n, ops, {}), target)
        with pytest.raises(ValueError, match="spin count"):
            _ = r.energy


@pytest.mark.parametrize("ground", [False, True])
def test_block_constituents_and_offsets(ground):
    u = glc.block()
    i, j = u.add_spin(.5), u.add_spin(.5, position=[.4])
    u.add_exchange(i, j, 1.)
    u.add_exchange(i, j, -.1, part="v")
    block = glc.model(field=[0, .1, .2])
    v = block.add_site(u)
    block.add_exchange(v[j], v[i], [1], .35)
    spin = glc.model(field=[0, .1, .2])
    a, b = spin.add_spin(.5), spin.add_spin(.5, [.4])
    spin.add_exchange(a, b, [0], .9)
    spin.add_exchange(b, a, [1], .35)
    results = []
    for model, scheme in [(block, glc.sites()), (spin, glc.cells())]:
        c = glc.nlce(model, order=3, expansion=scheme, betas=None if ground else grid,
                    ground_state=ground)
        c.add_observable({"x": glc.spin("x"), "z": glc.spin("z")})
        c.add_covariances()
        r = c.run()
        results.append([read(r, n, "xz", "xz") for n in r.orders])
    close(*results)


def test_square_box_regrouping():
    # Form P_11, P_12, P_L and P_22 independently of the NLCE builder.
    cell = glc.unit_cell([1, 0], [0, 1])
    cell.add_site([0, 0])
    model = glc.model(cell, spin=.5, field=[0, 0, .43])
    model.add_exchange(glc.neighbours(cell), 1)

    def patch(points):
        p = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, .43])
        sites = [p.add_spin(.5, [x/2, y/2]) for x, y in points]
        for i, j in itertools.combinations(range(len(sites)), 2):
            if math.dist(points[i], points[j]) == 1:
                p.add_exchange(sites[i], sites[j], [0, 0], 1)
        f = ed.system(from_glc(p).finite_cluster([1, 1], periodic=False))
        ops = {"x": f.probe([1, 0, 0])}
        return np.array([reference(f.h, ops, {}, b) for b in grid])

    square = [(0, 0), (0, 1), (1, 0), (1, 1)]
    site, pair, bend, plaquette = [patch(square[:n]) for n in range(1, 5)]
    w2 = pair - 2*site
    wl = bend - 3*site - 2*w2
    w4 = plaquette - 4*site - 4*w2 - 4*wl
    c = glc.nlce(model, order=2, expansion=glc.rectangles(ordering="extent"), betas=grid)
    c.add_observable("x", glc.spin("x"))
    result = c.run()
    close(read(result, 2, "x", {}), plaquette - 2*pair + site)
    close(read(result, 2, "x", {}) - read(result, 1, "x", {}) - 2*w2, 4*wl + w4)


@pytest.mark.parametrize("mixed", [False, True])
def test_regroup_overlapping_units(mixed):
    # One cell of five spins. Two triangles share a spin with a nonzero field.
    model = glc.model(field=[.19, 0., .27])
    sites = [model.add_spin(.5, [i/6]) for i in range(5)]
    triangles = [sites[:3], sites[2:]]
    for tri, j in zip(triangles, [.9, -.47]):
        for a, b in itertools.combinations(tri, 2):
            model.add_exchange(a, b, [0], j)

    def curve(m, scheme, order):
        c = glc.nlce(m, expansion=scheme, order=order, betas=grid)
        c.add_observable("x", glc.spin("x"))
        return c.run()

    scheme = glc.units([sites[:3]], remaining="bonds") if mixed else glc.units(triangles)
    last = 4 if mixed else 2
    r = curve(model, scheme, last)
    patch = ed.system(from_glc(model).finite_cluster([1], periodic=False))
    ops = {"x": patch.probe([1, 0, 0])}
    target = [reference(patch.h, ops, {}, b) for b in grid]
    close(read(r, last, "x", {}), target)
    close(read(curve(model, glc.bonds(), 6), 6, "x", {}), target)

    # Independent order-one reassembly, including every unowned link.
    def part(n, j):
        m = glc.model(field=[.19, 0, .27])
        a = [m.add_spin(.5, [i/6]) for i in range(n)]
        for i, k in itertools.combinations(a, 2):
            m.add_exchange(i, k, [0], j)
        p = ed.system(from_glc(m).finite_cluster([1], periodic=False))
        return np.array([reference(p.h, {"x": p.probe([1, 0, 0])}, {}, b) for b in grid])

    isolated = part(1, 0)
    tail = 3*part(2, -.47) - 4*isolated if mixed else part(3, -.47) - isolated
    close(read(r, 0, "x", {}), 5*isolated)
    close(read(r, 1, "x", {}), part(3, .9) + tail)


def test_unequal_oriented_probes_and_symmetries():
    # The Hamiltonian admits quarter turns. The probes break them.
    cell = glc.unit_cell([1, 0], [0, 1])
    cell.add_site([0, 0])
    m = glc.model(cell, spin=.5, field=[0, 0, .25])
    nn = glc.neighbours(cell)
    m.add_exchange(nn, 1.)
    tensor = [[0, .31, 0], [-.7, 0, .2], [.13, 0, -.5]]
    ops = {"x": glc.spin("x"), "y": glc.spin("y"),
           "link": glc.bond_operator(nn, tensors=[tensor, np.diag([.1, -.3, .5]).tolist()])}

    def solve(spatial, graphs, sectors, auto, real):
        c = glc.nlce(m, order=4, betas=grid, symmetry=spatial,
                    limits=dict(nlce_graphs=graphs, sector_blocks=sectors,
                                nlce_automorphisms=auto, thermal_real_arithmetic=real))
        c.add_observable(ops)
        c.add_covariances(momenta=[wave])
        result = c.run()
        return np.array([read(result, n, ops, ops) for n in result.orders])

    expected = solve(False, False, False, False, False)
    for flags in itertools.product([False, True], repeat=3):
        close(solve(*flags, True, True), expected)
    close(solve(True, True, True, False, False), expected)

def check_charge_prefix(r, m, n, betas):
    prev = 0
    for length in range(1, n+1):
        finite = ed.system(from_glc(m).finite_cluster([length], periodic=False))
        ops = {"z": finite.probe([0, 0, 1])}
        qops = {name: finite.probe(axis, momentum=[length*wave[0]])
                for name, axis in zip("xyz", np.eye(3))}
        target = np.array([reference(finite.h, ops, qops, b) for b in betas])
        close(read(r, length, ops, qops, [wave[0]]), target-prev)
        prev = target


@pytest.mark.parametrize("spin,n", [(.5, 5), (1, 3)])
@pytest.mark.parametrize("columns", [1, 3, 256])
@pytest.mark.parametrize("twisted", [True, False])
def test_component_columns_against_independent_thermal_ed(spin, n, columns, twisted):
    # At h=0, reflection and spin reversal produce repeated energies. A
    # chiral exchange and a negative field put the minimum in a later block.
    m = glc.model(field=[0, 0, -1.75 if twisted else 0])
    a = m.add_spin(spin)
    exchange = [[.7, .32, 0], [-.32, .7, 0], [0, 0, .31]] if twisted else 1.
    m.add_exchange(a, a, [1], exchange)
    betas = [0., 2.7, .4, .4, 6.]
    c = glc.nlce(m, order=n, betas=betas, limits={"nlce_batch_columns": columns})
    c.add_observable("z", glc.spin("z"))
    c.add_static_structure_factor({k: glc.spin(k) for k in "xyz"})
    r = c.run(threads=1)
    last = r["plan"]["orders"][-1]
    assert last["streamed_solves"] == last["solves"] == 1
    assert last["largest_sector"] <= last["largest_streamed_component"] < last["largest_dimension"]
    if not twisted:
        assert last["reused_components"] > 0
        assert last["projected_solves"] > 0
    check_charge_prefix(r, m, n, betas)


@pytest.mark.parametrize("seed", [51, 71, 91, 111])
def test_streamed_nonhermitian_images_and_cross_terms(seed):
    # Two isolated two-dimensional sectors and a spectator state. Every
    # probe reaches both other sectors with unrelated complex amplitudes.
    rng = np.random.default_rng(seed)
    def matrix(n):
        return rng.normal(size=(n, n))+1j*rng.normal(size=(n, n))
    h = np.zeros((5, 5), complex)
    for i, offset in [(0, 12.), (2, -10.)]:
        v = matrix(2)
        h[i:i+2, i:i+2] = v+v.conj().T+offset*np.eye(2)
    h[4, 4] = -14.
    ops = {k: matrix(5)/3 for k in "AB"}
    m = glc.model()
    a = m.add_local(h.tolist(), {k: op.tolist() for k, op in ops.items()})
    c = glc.nlce(m, order=1, expansion=glc.cells(), betas=[0, .3, 3., .1, 2000.])
    c.add_static_structure_factor({k: glc.operator(a, k) for k in ops})
    r = c.run()
    assert r["plan"]["orders"][-1]["largest_streamed_component"] == 2
    for i, beta in enumerate(r.betas):
        ref = ed.thermal(h, beta, operators=ops)
        for x, y in itertools.product(ops, repeat=2):
            close(r.covariance(x, y, per="cell").at_order(1)[i], ref["covariance", x, y])


@pytest.mark.parametrize("ground", [True, False])
def test_identical_open_chains_with_different_unit_subtractions(ground):
    # The same five-site path occurs three times. One partition places
    # its joint at the centre and two place it next to the end.
    m = glc.model(field=[.21, .11, 2.3])
    units = []
    for k, joint in enumerate((1, 2, 1)):
        sites = [m.add_spin(.5, [(5*k+i)/15]) for i in range(5)]
        for i in range(4):
            m.add_exchange(sites[i], sites[i+1], [0], .71)
        units.extend([sites[:joint+1], sites[joint:]])
    cfg = {"ground_state": True} if ground else {"betas": grid}
    c = glc.nlce(m, order=2, expansion=glc.units(units), symmetry=False, **cfg)
    c.add_observable("x", glc.spin("x"))
    r = c.run()
    row = r["plan"]["orders"][2]
    assert row["solves"] == 1 and row["translated"] == 3
    assert row["weights"] == 2

    def chain(length):
        model = glc.model(field=[.21, .11, 2.3])
        v = [model.add_spin(.5, [i/length]) for i in range(length)]
        for a, b in zip(v, v[1:]):
            model.add_exchange(a, b, [0], .71)
        p = ed.system(from_glc(model).finite_cluster([1], periodic=False))
        ops = {"x": p.probe([1, 0, 0])}
        if ground:
            return np.array(ground_reference(p.h, ops, {}))
        return np.array([reference(p.h, ops, {}, beta) for beta in grid])

    site = chain(1)
    close(read(r, 0, "x", {}), 15*site)
    close(read(r, 1, "x", {}), 2*(chain(2)+chain(4))+2*chain(3)-3*site)
    close(read(r, 2, "x", {}), 3*chain(5))


@pytest.mark.parametrize("seed", [53, 120])
@pytest.mark.parametrize("ground", [False, True])
def test_site_and_bond_increments_from_open_ring(seed, ground):
    """GLC-ED traces of open paths give every proper weight of the ring."""
    rng = np.random.default_rng(seed)
    j = rng.uniform(-.4, .4, size=(3, 3))
    coupling = ((j+j.T)/2).tolist()
    field = [.3, -.5, 1.4]
    n = 5
    cfg = {"ground_state": True} if ground else {"betas": grid}

    def patch(size, closed):
        model = glc.model(field=field)
        sites = [model.add_spin(.5, [i/size]) for i in range(size)]
        for i in range(size-1+closed):
            model.add_exchange(sites[i], sites[(i+1) % size], [0], coupling)
        p = ed.system(from_glc(model).finite_cluster([1], periodic=False))
        ops = {"y": p.probe([0, 1, 0]), "z": p.probe([0, 0, 1])}
        if ground:
            return model, np.array(ground_reference(p.h, ops, {}))
        return model, np.array([reference(p.h, ops, {}, beta) for beta in grid])

    model, ring = patch(n, True)
    paths = [np.zeros_like(ring)] + [patch(k, False)[1] for k in range(1, n+1)]
    for scheme, start in [(glc.sites(), 1), (glc.bonds(), 0)]:
        c = glc.nlce(model, expansion=scheme, order=n, symmetry=False, **cfg)
        c.add_observable({"y": glc.spin("y"), "z": glc.spin("z")})
        result = c.run()
        for k in range(start, n):
            # Each proper order has n paths. On an open chain, adjacent
            # lengths differ by the sum of all weights ending at one end.
            length = k + 1 - start
            target = n*(paths[length] - paths[length-1])
            close(read(result, k, "yz", {}), target)
        close(read(result, n, "yz", {}), ring)
        rows = result["plan"]["orders"]
        assert all(row["weights"] == 1 for row in rows)
        assert all(row["translated"] == n for row in rows[:-1])
        assert rows[-1]["translated"] == 1


@pytest.mark.parametrize("ground", [False, True])
@pytest.mark.parametrize("cache", [0, 1, 2**20])
@pytest.mark.parametrize("basis", [False, True])
def test_factored_unequal_sites_and_ordered_probes(ground, cache, basis):
    # D=72. Direct Hilbert-space trace, with a reversed complex link,
    # both ordered non-Hermitian covariances and an independent Kubo source.
    m = glc.model()
    x, y = np.diag(np.arange(8)*.41), np.diag(np.arange(9)*.59)
    u, v = np.diag(np.linspace(.3, .6, 7), 1), np.diag(np.linspace(.6, .2, 8), 1)
    a = m.add_local(x.tolist(), {"u": u.tolist(), "d": u.T.tolist(),
                                 "w": (u+u.T).tolist()})
    b = m.add_local(y.tolist(), {"u": v.tolist(), "d": v.T.tolist(),
                                 "w": (v+v.T).tolist(), "i": (1j*v.T).tolist()}, position=[.2])
    m.add_product(a, "u", b, "u", [0], coefficient=.4j)
    m.add_product(b, "d", a, "d", [0], coefficient=-.4j)
    # Cancellation inside a local sum must precede sector discovery.
    for s in (1., -1.):
        m.add_product(b, "w", a, "w", [0], coefficient=s)
    t = np.kron(u, v)
    h = np.kron(x, np.eye(9))+np.kron(np.eye(8), y)+.4j*(t-t.T)
    ops = {"p": np.kron(u+u.T, v+v.T)}
    qops = {"q": t.T, "r": 1j*t.T}
    beta = [0., .3, 2.]
    target = (ground_reference(h, ops, qops) if ground else
              [reference(h, ops, qops, k) for k in beta])
    c = glc.nlce(m, order=2, betas=None if ground else beta, ground_state=ground,
                limits={"kernel_cache_bytes": cache, "nlce_measurement_basis": basis})
    c.add_observable("p", glc.product(m.cell.bond(b, a, [0]), "w", "w"))
    c.add_static_structure_factor({"q": glc.product(m.cell.bond(a, b, [0]), "d", "d"),
                                   "r": glc.product(m.cell.bond(b, a, [0]), "i", "d")})
    p = c.plan()["plan"]
    assert p["factored_operators"] == 4 and p["operator_cache_bytes"] == 0
    r = c.run()
    if basis:
        row = r.plan.orders[-1]
        # Reversal exchanges the 8- and 9-state factors, leaving r = i q.
        assert row["measurement_rank"] == 2 and row["measurement_inputs"] == 3
    assert 0 <= r["plan"]["operator_cache_bytes"] <= cache
    assert bool(r["plan"]["operator_cache_bytes"]) == (cache > 1)
    close(read(r, 2, ops, qops, q=[0]), target)


def trace_in_physical_basis(h, ops, beta, times, pairs):
    """Independent full-density-matrix reference, no GLC symmetry decomposition."""
    e, u = np.linalg.eigh(h)
    p = np.exp(-beta*(e-e[0]))
    rho = (u*(p/p.sum())) @ u.conj().T
    centred = {a: op - np.trace(rho @ op)*np.eye(len(h)) for a, op in ops.items()}
    result = {pair: [] for pair in pairs}
    for t in times:
        evolution = (u*np.exp(-1j*e*t)) @ u.conj().T
        for a, b in pairs:
            evolved = evolution.conj().T @ centred[a] @ evolution
            result[a, b].append(np.trace(rho @ evolved.conj().T @ centred[b]))
    return {pair: np.asarray(v) for pair, v in result.items()}, rho


@pytest.mark.parametrize("backend", ["local", "spin"])
@pytest.mark.parametrize("beta", [0., .73, 5.])
@pytest.mark.parametrize("scheme,n", [(glc.sites(), 3), (glc.bonds(), 3), (glc.cells(), 1),
                                         (glc.rectangles(), 1)])
def test_time_correlations_finite_triangle(backend, beta, scheme, n):
    rng = np.random.default_rng(191)
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[.17, .33, -.42])
    sites = [m.add_spin(s, p) for s, p in zip([.5, 1, .5], [[0, 0], [.4, 0], [.1, .5]])]
    links = [m.add_exchange(sites[i], sites[j], [0, 0], rng.normal(size=(3, 3)).tolist())
             for i, j in [(0, 1), (1, 2), (2, 0)]]
    finite = ed.system(from_glc(m).finite_cluster([1, 1], periodic=False))
    weights = [1., -.3, .6]
    ops = {"z": finite.probe([0, 0, 1], weights=weights), "y": finite.probe([0, 1, 0]),
           "v": finite.h-finite.onsite}
    probes = {"z": glc.spin("z", weights=weights), "y": glc.spin("y"), "v": glc.bond_energy(links)}
    pairs = list(itertools.product(ops, repeat=2))
    times = [.71, -.24, 0., .3, -.24]
    target, _ = trace_in_physical_basis(finite.h, ops, beta, times, pairs)
    c = glc.nlce(m, order=n, expansion=scheme, betas=[beta], backend=backend,
                 limits={"nlce_batch_columns": 2})
    c.add_observable({"v": probes["v"], "y": probes["y"]})
    c.add_static_structure_factor(probes)
    c.add_time_correlations(probes, pairs=pairs, times=times)
    r = c.run()
    thermo = ed.thermal(finite.h, beta, operators=ops)
    close(r.susceptibility("v", "y", per="cell").at_order(n)[0], thermo["susceptibility", "v", "y"])
    for a, b in pairs:
        close(r.time_correlation(a, b, per="cell").at_order(n), target[a, b])
        close(r.time_correlation(a, b).at_order(n), target[a, b]/3)
        close([v[2] for v in r.time_correlation(a, b).increments],
              [v[0] for v in r.covariance(a, b).increments])


@pytest.mark.parametrize("beta", [0., .43, 4.])
@pytest.mark.parametrize("blocks", [True, False])
def test_real_time_nonnormal_probes_and_derivatives(beta, blocks):
    # Degenerate levels span different components. Measure unrelated complex
    # A and B, with nonzero means, in both orders. Keep cross-sector targets.
    rng = np.random.default_rng(42)
    def random_matrix(n):
        return (rng.normal(size=(n, n))+1j*rng.normal(size=(n, n)))/4
    h = np.zeros((6, 6), complex)
    v = random_matrix(3)
    h[:3, :3] = h[3:, 3:] = v + v.conj().T
    ops = {a: random_matrix(6) for a in "AB"}
    m = glc.model()
    s = m.add_local(h.tolist(), {a: op.tolist() for a, op in ops.items()})
    probes = {a: glc.operator(s, a) for a in ops}
    dt = .003
    times = [-2*dt, -dt, 0, dt, 2*dt, .41, .82]
    pairs = list(itertools.product(ops, repeat=2))
    target, rho = trace_in_physical_basis(h, ops, beta, times, pairs)
    c = glc.nlce(m, order=1, betas=beta, limits=dict(sector_blocks=blocks, nlce_batch_columns=1))
    c.add_time_correlations(probes, times=times, pairs=pairs)
    r = c.run()
    assert not r.plan.orders[-1]["streamed_solves"]
    for a, b in pairs:
        z = np.asarray(r.time_correlation(a, b, per="cell").at_order(1))
        close(z, target[a, b])
        d1 = (z[0]-8*z[1]+8*z[3]-z[4])/(12*dt)
        d2 = (-z[0]+16*z[1]-30*z[2]+16*z[3]-z[4])/(12*dt**2)
        comm = h@ops[b]-ops[b]@h
        np.testing.assert_allclose(d1, -1j*np.trace(rho@ops[a].conj().T@comm), atol=2e-10, rtol=1e-9)
        np.testing.assert_allclose(d2, -np.trace(rho@ops[a].conj().T@(h@comm-comm@h)),
                                   atol=5e-10, rtol=1e-9)


@pytest.mark.parametrize("beta", [0., 1.])
@pytest.mark.parametrize("scheme", [glc.sites(), glc.rectangles()])
@pytest.mark.parametrize("reduced", [True, False])
def test_open_chain_time_currents_and_subtraction(beta, scheme, reduced):
    # A chain NLCE partial sum at order n equals the difference of the n
    # and n-1 site extensive traces. Check every order with oriented currents.
    m = glc.model()
    a = m.add_spin(.5)
    b = m.add_exchange(a, a, [1], 1.)
    xy = [[0, 1, 0], [-1, 0, 0], [0, 0, 0]]
    probes = {"j": glc.bond_operator(b.bond, xy), "x": glc.spin("x")}
    c = glc.nlce(m, order=6, expansion=scheme, betas=beta, symmetry=reduced,
                 limits=dict(sector_blocks=reduced, nlce_graphs=reduced, nlce_weight_reuse=reduced))
    pairs = [("j", "j"), ("x", "j"), ("x", "x")]
    times = [0., -.21, .38, 1.15]
    c.add_time_correlations(probes, times=times, pairs=pairs)
    r = c.run()
    prev = {pair: 0 for pair in pairs}
    sx = np.array([[0, 1], [1, 0]])/2
    sy = np.array([[0, -1j], [1j, 0]])/2
    current = np.kron(sx, sy)-np.kron(sy, sx)
    for n in r.orders:
        finite = ed.system(from_glc(m).finite_cluster([n], periodic=False))
        j = np.zeros_like(finite.h, dtype=complex)
        for i in range(n-1):
            j += np.kron(np.kron(np.eye(2**i), current), np.eye(2**(n-i-2)))
        ops = {"x": finite.probe([1, 0, 0]), "j": j}
        value, _ = trace_in_physical_basis(finite.h, ops, beta, times, pairs)
        for pair in pairs:
            close(r.time_correlation(*pair).at_order(n), value[pair]-prev[pair])
        prev = value


@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("field", [0., .31])
def test_thermal_dense_spectra_against_independent_ed(backend, stream, field):
    # SU(2) multiplets in zero field, split levels otherwise. The uniform
    # z source is a label on each connected Sz component.
    m = glc.model(field=[0, 0, field])
    sites = [m.add_spin(s, [i/4]) for i, s in enumerate([.5, 1, .5, 1])]
    for i, j in enumerate([.48, -.73, 1.12]):
        m.add_exchange(sites[i], sites[i+1], [0], j)
    finite = ed.system(from_glc(m).finite_cluster([1], periodic=False))
    ops = {"z": finite.probe([0, 0, 1])}
    target = [reference(finite.h, ops, {}, b) for b in grid]
    solvers = ["eigen", "mkl"] if glc.has_nlce_mkl else ["eigen"]
    if glc.nlce_cuda_available():
        solvers.append("cuda")
    for solver in solvers:
        c = glc.nlce(m, order=1, expansion=glc.cells(), backend=backend,
                     dense_solver=solver, arithmetic="double", betas=grid,
                     limits={"nlce_sector_streaming": stream, "nlce_plan_sectors": stream})
        c.add_observable("z", glc.spin("z"))
        r = c.run(threads=1)
        row = r["plan"]["orders"][-1]
        assert row["dense_blocks"] and row["label_solves"]
        assert row["mkl_blocks"] == (row["dense_blocks"] if solver == "mkl" else [])
        assert row["cuda_blocks"] == (row["dense_blocks"] if solver == "cuda" else [])
        close(read(r, 1, ops, {}), target)


@pytest.mark.skipif(not glc.has_spglib, reason="axial NLCE requires spglib")
@pytest.mark.parametrize("solver", ["eigen", "mkl", "cuda"])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("field", [0., .47])
def test_axial_open_square_against_physical_trace(solver, stream, field):
    if solver == "cuda" and not glc.nlce_cuda_available():
        pytest.skip("CUDA device required")
    if solver == "mkl" and not glc.has_nlce_mkl:
        pytest.skip("optional oneMKL")
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, field])
    sites = [m.add_spin(.5, p) for p in [[-.2, -.2], [.2, -.2], [.2, .2], [-.2, .2]]]
    # Rotating the directed DM vector and compass tensor around a finite
    # square leaves a C4 symmetry. The site coefficients break every rotation.
    rot = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    j = np.array([[.6, .12, .1], [-.12, .3, -.19], [-.1, .19, .72]])
    for i in range(4):
        m.add_exchange(sites[i], sites[(i+1) % 4], [0, 0], j.tolist())
        j = rot @ j @ rot.T
    finite = ed.system(from_glc(m).finite_cluster([1, 1], periodic=False))
    weights = [1, -.7, .1, 0]
    probes = {"u": glc.spin([.3, .2, .7], weights=weights), "y": glc.spin("y")}
    qops = {"u": finite.probe([.3, .2, .7], weights=weights, momentum=wave),
            "y": finite.probe([0, 1, 0], momentum=wave)}
    c = glc.nlce(m, order=4, betas=grid, symmetry=dict(action="axial"),
                 arithmetic="double", dense_solver=solver,
                 limits=dict(nlce_sector_streaming=stream, nlce_plan_sectors=stream))
    c.add_static_structure_factor(probes)
    r = c.run()
    assert r["plan"]["orders"][1]["solves"] == 1
    assert r["plan"]["orders"][1]["translated"] == 4
    close(read(r, 4, {}, qops), [reference(finite.h, {}, qops, beta) for beta in grid])


@pytest.mark.skipif(not glc.has_spglib, reason="spin-space inference requires spglib")
@pytest.mark.parametrize("anti", [False, True])
@pytest.mark.parametrize("scheme,n", [(glc.sites(), 3), (glc.bonds(), 2)])
@pytest.mark.parametrize("mode", ["thermal", "time", "ground"])
@pytest.mark.parametrize("basis", [False, True])
def test_spin_space_open_elbow(anti, scheme, n, mode, basis):
    # A finite three-spin cluster. Reflection exchanges two links only
    # after a spin transformation unrelated to the real-space mirror.
    normal = np.array([2., -1., 2.])/3
    mirror = np.eye(3) - 2*np.outer(normal, normal)
    rotation = mirror if anti else -mirror
    field = [.6, 1.2, 0] if anti else (1.3*normal).tolist()
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=field)
    a, b, c = [m.add_spin(.5, p) for p in [[0, 0], [.27, 0], [0, .27]]]
    j = np.array([[.52, .11, .07], [-.11, .12, .06], [.037, -.06, .24]])
    m.add_exchange(a, b, [0, 0], j.tolist())
    m.add_exchange(a, c, [0, 0], (rotation @ j @ rotation.T).tolist())
    finite = ed.system(from_glc(m).finite_cluster([1, 1], periodic=False))
    weights = [1., -.7, .33]
    probes = {"u": glc.spin([.3, .2, .7], weights=weights), "y": glc.spin("y")}

    def matrices(q):
        return {"u": finite.probe([.3, .2, .7], weights=weights, momentum=q),
                "y": finite.probe([0, 1, 0], momentum=q)}

    ops, qops = matrices([0, 0]), matrices(wave)
    ground = mode == "ground"
    opts = {} if ground else dict(betas=[.73] if mode == "time" else grid)
    calc = glc.nlce(m, order=n, expansion=scheme, solver="ed", ground_state=ground,
                    symmetry=dict(action="spin_space", antiunitary=anti, require_reduction=True),
                    limits=dict(nlce_measurement_basis=basis), **opts)
    calc.add_observable(probes)
    calc.add_static_structure_factor(probes)
    if mode == "time":
        times = [.61, 0., -.78, .04]
        pairs = [("u", "y"), ("y", "u"), ("y", "y")]
        calc.add_time_correlations(probes, pairs=pairs, times=times)
    r = calc.run()
    assert r["plan"]["orders"][-2]["solves"] == 1
    assert r["plan"]["orders"][-2]["translated"] == 2
    assert bool(r.plan.orders[-2].get("measurement_basis_solves")) == basis
    assert r["plan"].get("antiunitary_operations", 0) == int(anti)
    target = (ground_reference(finite.h, ops, qops) if ground else
              [reference(finite.h, ops, qops, beta) for beta in opts["betas"]])
    close(read(r, n, ops, qops), target)
    if mode == "time":
        traces, _ = trace_in_physical_basis(finite.h, ops, .73, times, pairs)
        for pair, trace in traces.items():
            close(r.time_correlation(*pair, per="cell").at_order(n), trace)


@pytest.mark.parametrize("spin,n", [(.5, 6), (1, 4)])
@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("arithmetic", ["double", "floating"])
def test_reduced_gibbs_tensor(spin, n, backend, arithmetic):
    # A complex finite ring with overlapping and disjoint bond products.
    # All four spin directions include zero masks on some sites.
    rng = np.random.default_rng(341)
    m = glc.model(field=[.25, .11, -.71])
    sites = [m.add_spin(spin, [i/n]) for i in range(n)]
    links = [m.add_exchange(sites[i], sites[(i+1) % n], [0],
                            (.14*rng.normal(size=(3, 3))).tolist()) for i in range(n)]
    sys = ed.system(from_glc(m).finite_cluster([1], periodic=False))
    weights = [0 if i == 1 else (-1)**i for i in range(n)]
    dirs = dict(x=[1, 0, 0], y=[0, 1, 0], z=[0, 0, 1], mix=[.21, -.38, .73])
    probes = {k: glc.spin(d, weights=weights) for k, d in dirs.items()}
    probes["b"] = glc.bond_energy(links)
    ops = {k: sys.probe(d, weights=weights) for k, d in dirs.items()}
    ops["b"] = sys.h - sys.onsite
    betas = [.71, 0., .71]
    ref = [reference(sys.h, {}, ops, b) for b in betas]
    for flags in (dict(nlce_measurement_basis=False, nlce_sector_streaming=False),
                  dict(nlce_measurement_basis=True, nlce_sector_streaming=True), {}):
        c = glc.nlce(m, expansion=glc.cells(), order=1, betas=betas, symmetry=False,
                     arithmetic=arithmetic, backend=backend, limits=flags)
        c.add_static_structure_factor(probes)
        r = c.run(threads=1)
        row = r.plan.orders[-1]
        if flags.get("nlce_measurement_basis", True):
            assert row["density_solves"] == 1
            links_per_bond = 9 if backend == "local" else 1
            assert row["measurement_inputs"] == n*(4 + links_per_bond)
            assert row["measurement_rank"] == 3*(n-1)+n*links_per_bond
        close(read(r, 1, {}, ops, [0.]), ref)


@pytest.mark.parametrize("seed", [61, 894, 31])
def test_complex_linear_span_and_ordered_times(seed):
    rng = np.random.default_rng(seed)
    def draw():
        return (rng.integers(-8, 9, (8, 8)) + 1j*rng.integers(-8, 9, (8, 8)))/32
    a, b, h = draw(), draw(), draw()
    h += h.conj().T
    ops = dict(a=a, b=b, c=a*.5 + 1j*b, d=b - .25j*a)
    m = glc.model()
    s = m.add_local(h.tolist(), {k: v.tolist() for k, v in ops.items()})
    probes = {k: glc.operator(s, k) for k in ops}
    beta, times = .51, [.3, 0., -.21, .93]
    pairs = [("c", "d"), ("a", "c"), ("b", "d")]
    target, _ = trace_in_physical_basis(h, ops, beta, times, pairs)
    for basis in [False, True]:
        c = glc.nlce(m, order=1, betas=[beta], limits=dict(nlce_measurement_basis=basis))
        c.add_static_structure_factor(probes)
        c.add_time_correlations(probes, times=times, pairs=pairs)
        r = c.run()
        row = r.plan.orders[-1]
        if basis:
            assert row["measurement_inputs"] == 8 and row["measurement_rank"] == 4
        assert not row.get("density_solves")
        for pair in pairs:
            close(r.time_correlation(*pair, per="cell").at_order(1), target[pair])
        close(read(r, 1, {}, ops, [0]), [reference(h, {}, ops, beta)])


@pytest.mark.parametrize("twisted", [True, False])
def test_gibbs_covariance_in_charge_sectors(twisted):
    # In a charge sector the middle of A†B may leave the sector. At zero
    # field spin reversal and reflection also transport whole components.
    m = glc.model(field=[0, 0, -.61 if twisted else 0.])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[.7, .32, 0], [-.32, .7, 0], [0, 0, .31]] if twisted else 1.)
    n, betas = 7, [0., 1.2, 5.]
    c = glc.nlce(m, order=n, betas=betas, limits=dict(nlce_plan_sectors=True))
    c.add_observable("z", glc.spin("z"))
    c.add_static_structure_factor({k: glc.spin(k) for k in "xyz"})
    r = c.run(threads=1)
    row = r.plan.orders[-1]
    assert row["density_solves"] == 1
    assert row["label_responses"] == 1
    if not twisted:
        assert row["reused_components"] > 0 and row["projected_solves"] == 1
    check_charge_prefix(r, m, n, betas)


@pytest.mark.parametrize("seed", [12, 45, 87])
@pytest.mark.parametrize("solver", ["eigen", "cpu", "mkl", "cuda"])
def test_charge_sweep_random_dm_chain(seed, solver):
    """Every linked order from full independent Hamiltonians at each field."""
    if solver == "cuda" and not glc.nlce_cuda_available():
        pytest.skip("CUDA device required")
    if solver == "mkl" and not glc.has_nlce_mkl:
        pytest.skip("oneMKL required")
    rng = np.random.default_rng(seed)
    j, d, z, field = rng.normal(size=4)
    shifts = [0, *rng.uniform(-2, 2, size=3)]
    m = glc.model(field=[0, 0, field])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[j, d, 0], [-d, j, 0], [0, 0, z]])
    c = glc.nlce(m, order=5, betas=grid, dense_solver=solver,
                 arithmetic="double" if solver != "eigen" else "floating",
                 limits=dict(nlce_sector_streaming=True, nlce_cuda_min_dimension=1))
    c.add_observable("Z", glc.spin("z"))
    c.set_charge_sweep("Z", shifts)
    r = c.run(threads=1)
    if solver in ("mkl", "cuda"):
        assert r.plan.orders[-1][solver + "_blocks"]
    prev = 0
    for n in range(1, 6):
        finite = ed.system(from_glc(m).finite_cluster([n], periodic=False))
        op = finite.probe([0, 0, 1])
        target = np.array([reference(finite.h - x*op, {"Z": op}, {}, beta)
                           for x in shifts for beta in grid])
        np.testing.assert_allclose(read(r, n, ["Z"], {}), target-prev, rtol=2e-12, atol=2e-12)
        prev = target


@pytest.mark.parametrize("seed", [37, 71, 204])
@pytest.mark.parametrize("stream", [False, True])
def test_charge_sweep_mixed_local_sectors(seed, stream):
    """Mixed dimensions, complex edges and two affine charges."""
    rng = np.random.default_rng(seed)
    m = glc.model()
    links = []
    h = 0
    q = 0
    eye = [np.eye(d) for d in (2, 3, 2)]
    def embed(i, op):
        return ed.tensor_product(*(op if k == i else base for k, base in enumerate(eye)))
    for i, one in enumerate(eye):
        diag = np.diag(rng.normal(size=len(one)))
        v = np.diag(rng.normal(size=len(one)-1), 1)
        links.append((m.add_local(diag.tolist(), {"l": v.tolist(), "r": v.T.tolist()},
                                  position=[i/3]), v))
        q += embed(i, np.diag(np.arange(len(one))))
        h += embed(i, diag)
    for i, (a, left) in enumerate(links):
        j = (i+1) % 3
        b, right = links[j]
        f = complex(*rng.normal(size=2))
        m.add_product(a, "l", b, "r", [0], f)
        m.add_product(a, "r", b, "l", [0], f.conjugate())
        term = f * (embed(i, left) @ embed(j, right.T))
        h += term + term.conj().T
    # A nonzero affine offset affects log Z and the energy but no variance.
    shifts = [1.3, 0., -.22]
    ops = {"N": q, "A": -2*q + 3*np.eye(len(q))}
    target = [reference(h - x*ops["A"], ops, {}, beta) for x in shifts for beta in grid]
    for scheme, order in [(glc.sites(), 3), (glc.bonds(), 3), (glc.cells(), 1),
                          (glc.rectangles(), 1)]:
        c = glc.nlce(m, order=order, betas=grid, expansion=scheme,
                     limits=dict(nlce_sector_streaming=stream))
        c.add_observable("N", glc.onsite([np.diag(np.arange(len(t))).tolist() for t in eye]))
        c.add_observable("A", glc.onsite([np.diag(1-2*np.arange(len(t))).tolist() for t in eye]))
        c.set_charge_sweep("A", shifts)
        r = c.run(threads=1)
        np.testing.assert_allclose(read(r, order, ops, {}), target, atol=2e-12, rtol=2e-12)
