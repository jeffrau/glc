"""Fixed-temperature Taylor coefficients and independent physical trace checks."""
import json
import math

import pytest
import glc

np = pytest.importorskip("numpy")
strong = glc.experimental.strong_coupling


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)


def same(a, b):
    for name, coeffs in a["coefficients"].items():
        other = b["coefficients"][name]
        if name == "free_energy" and 0 in a.betas:
            for j, beta in enumerate(a.betas):
                if not beta:
                    assert all(row[j] is None for row in coeffs + other)
            close(np.array(coeffs, float), np.array(other, float))
        else:
            close(coeffs, other)


def dimers(bilayer, exchange=1, weak=1):
    m = glc.model(glc.unit_cell([1, 0], [0, 1])) if bilayer else glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5)
    m.add_exchange(a, b, [0, 0] if bilayer else [0], exchange)
    if bilayer:
        for k in ([1, 0], [0, 1]):
            for i in (a, b):
                m.add_exchange(i, i, k, weak)
    else:
        m.add_exchange(b, a, [1], weak)
    return m, [[a, b]]


def data(seed, split=0.):
    rng = np.random.default_rng(seed)

    def op(d):
        x = rng.normal(size=(d, d))+1j*rng.normal(size=(d, d))
        return (x+x.conj().T) / (2*d)

    x, y, u, q, r = (op(d) for d in [2, 3, 2, 2, 3])
    h = np.diag([0., .63])
    k = np.diag([0., split, 1.41])
    i, j = np.eye(2), np.eye(3)
    m = glc.model()
    a = m.add_local(h, {"X": x}, v=u)
    b = m.add_local(k, {"Y": y}, position=[.3])
    m.add_product(a, "X", b, "Y", [0])
    ops = (np.kron(h, j)+np.kron(i, k), np.kron(x, y)+np.kron(u, j),
           np.kron(q, j)+np.kron(i, r))
    return m, glc.onsite([q, r]), ops


def ed_coefficients(ops, beta, n):
    """One enlarged exponential, in the original physical basis."""
    expm = pytest.importorskip("scipy.linalg").expm
    h, v, q = ops
    d = len(h)
    shift = lambda m: np.eye(m, k=1)
    # The leading block row contains exp's Taylor coefficients, with
    # multiplication by lambda or s represented by nilpotent shifts.
    joint = (np.kron(np.eye(3*(n+1)), h)
             + np.kron(np.kron(shift(n+1), np.eye(3)), v)
             - np.kron(np.kron(np.eye(n+1), shift(3)), q))
    e = expm(-beta*joint)
    def traces(a):
        return np.array([np.trace(a[:d, j*d:(j+1)*d]).real
                         for j in range(3*(n+1))]).reshape(-1, 3)
    z, s, ss = traces(e).T
    mul = lambda x, y: np.convolve(x, y)[:n+1]
    inv = np.zeros_like(z)
    inv[0] = 1/z[0]
    for k in range(1, n+1):
        inv[k] = -z[1:k+1] @ inv[k-1::-1]/z[0]
    p = np.r_[np.log(z[0]), mul(np.arange(1, n+1)*z[1:], inv)[:n]/np.arange(1, n+1)]
    mean = mul(s, inv)
    u = mul(traces(joint @ e)[:, 0], inv)
    uu = mul(traces(joint @ joint @ e)[:, 0], inv)
    return dict(log_partition=p, energy=u, heat_capacity=beta**2*(uu-mul(u, u)),
                free_energy=-p/beta, entropy=p+beta*u, expectation=mean/beta,
                susceptibility=(2*mul(ss, inv)-mul(mean, mean))/beta)


@pytest.mark.parametrize("seed,split", [(13, 0.), (55, 1e-13), (9, .82)])
def test_full_exponential(seed, split):
    model, source, ops = data(seed, split)
    grid = [.18, 1.13, 3.2]
    for method in ["paths", "dense"]:
        c = strong(model, order=4, betas=grid, algorithm=method)
        c.add_observable("q", source)
        r = c.run(threads=1)
        for j, beta in enumerate(grid):
            for name, target in ed_coefficients(ops, beta, 4).items():
                close(np.array(r["coefficients"][name])[:, j], target)
        # Check the first omitted power with direct finite-coupling ED.
        h, v, _ = ops
        for sign in (-1, 1):
            def error(x):
                z = np.exp(-grid[1]*np.linalg.eigvalsh(h+x*v)).sum()
                return abs(math.log(z)-r.log_partition().evaluate(x)[1])
            e = [error(sign*x) for x in (.06, .03, .015)]
            assert 22 < e[1]/e[2] < 43
        if method == "dense":
            assert max(x["forbidden_residual"] for x in r["supports"]) < 1e-12


def test_degenerate_basis_and_reversed_product():
    m, source, _ = data(11)
    c = strong(m, betas=[.07, 1.25, 8], order=3)
    c.add_observable("q", source)
    cfg = glc.native_input(c.request())
    orig = c.run()
    rng = np.random.default_rng(42)
    u = np.eye(3, dtype=complex)
    u[:2, :2] = np.linalg.qr(rng.standard_normal((2, 2))+1j*rng.standard_normal((2, 2)))[0]
    def rotate(a):
        def number(z):
            return complex(*z) if isinstance(z, list) else z
        b = u.conj().T @ np.array([[number(z) for z in row] for row in a]) @ u
        return [[[x.real, x.imag] for x in row] for row in b]
    site = cfg["model"]["sites"][1]
    site["operators"]["Y"] = rotate(site["operators"]["Y"])
    obs = cfg["observable"]["matrices"]
    obs[1] = rotate(obs[1])
    prod = cfg["model"]["products"][0]
    for a, b in (("a", "b"), ("left", "right")):
        prod[a], prod[b] = prod[b], prod[a]
    same(glc.run(cfg), orig)


@pytest.mark.parametrize("h", [-1.3, 0., 1e-14, 1.3])
def test_transverse_spin(h):
    m = glc.model()
    x = [[0., .5], [.5, 0.]]
    m.add_local([[-h/2, 0], [0, h/2]], {"X": x}, v=-np.array(x))
    c = strong(m, order=5, betas=[0, 1.4, 23])
    c.add_observable("X", glc.onsite([x]))
    r = c.run()
    for j, b in enumerate(r.betas):
        chi = math.tanh(b*h/2)/(2*h) if h else b/4
        close(r.susceptibility("X").coefficients[0][j], chi)
        close(r.log_partition().coefficients[2][j], b*chi/2)
        for k in (1, 3, 5):
            assert r.log_partition().coefficients[k][j] == 0
        for n in range(4):
            close(r.susceptibility("X").coefficients[n][j],
                  (n+1)*r.expectation("X").coefficients[n+1][j])


def test_commuting_and_shift():
    def solve(shift):
        m = glc.model()
        z = np.diag([.5, -.5])
        a = m.add_local(shift*np.eye(2), {"Z": z})
        b = m.add_local(np.zeros((2, 2)), {"Z": z})
        m.add_product(a, "Z", b, "Z", [0])
        return strong(m, betas=[2], order=4).run()
    a, b = solve(0.), solve(-128.)
    close(a.log_partition().series(index=0).coefficients, [math.log(4), 0, 1/8, 0, -1/192])
    close(a.heat_capacity().coefficients, b.heat_capacity().coefficients)
    close(a.entropy().coefficients, b.entropy().coefficients)
    close(np.subtract(a.energy().coefficients, b.energy().coefficients)[:, 0], [128, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="spin count"):
        a.entropy(per="site")


@pytest.mark.parametrize("bilayer", [False, True])
@pytest.mark.parametrize("axis", ["z", "x"])
def test_source_factorization_and_embeddings(bilayer, axis):
    m, blocks = dimers(bilayer)
    def run(threads, **limits):
        c = strong(m, order=4, blocks=blocks, betas=[.01, 1., 4., 20.], limits=limits)
        c.add_observable("q", glc.spin(axis))
        return c.run(threads=threads)
    r = run(1)
    assert r["odd_bridges"] and r["conserved_source"] == (axis == "z")
    assert sum(s["bridge_splits"] for s in r["supports"]) > 0
    assert [s["placements"] for s in r["supports"][1:]] == (
        [2, 6, 22, 88] if bilayer else [1, 1, 1, 1])
    same(r, run(2 if glc.has_openmp else 1, selection_rules=False, thermal_scalar_sources=False))
    same(r, run(1, thermal_bridge_responses=False))
    if axis == "z":
        same(r, run(1, local_graphs=False))
    for j, beta in enumerate(r.betas):
        chi = 2*beta/(math.exp(beta)+3)
        close(r.susceptibility("q").coefficients[0][j], chi)
        close(r.susceptibility("q").coefficients[1][j], -(2 if bilayer else .5)*chi**2)
        # Two physical links on the same pair interfere coherently.
        x = math.exp(-beta)
        diag = 1-x*x+2*beta*x+8*x*(1-x)+4*beta*x*x
        off = 1-x*x+2*beta*x-8*x*(1-x)+4*beta*x*x
        close(r.log_partition().coefficients[2][j],
              3*beta*(4*(diag+off) if bilayer else diag)/(32*(1+3*x)**2))


@pytest.mark.parametrize("size,spin", [(1, 1), (2, .5), (3, .5)])
def test_field_direction(size, spin):
    # Simultaneously rotate field and probe in an isotropic chain. In
    # tilted frames the forbidden transitions are known only to roundoff.
    def solve(axis, *, source=True, **limits):
        axis = np.array(axis)/np.linalg.norm(axis)
        m = glc.model(field=list(.3*axis))
        sites = [m.add_spin(spin) for _ in range(size)]
        for i in range(size if size == 3 else size-1):
            m.add_exchange(sites[i], sites[(i+1) % size], [0], 1.)
        m.add_exchange(sites[-1], sites[0], [1], .2)
        c = strong(m, order=2, betas=[.5, 2.], blocks=[sites], limits=limits)
        if source:
            c.add_observable("q", glc.spin(list(axis)))
        return c.run(threads=1)

    z = solve([0, 0, 1])
    assert z["conserved_source"]
    for axis in ([1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 1], [.1, .2, .3]):
        r = solve(axis)
        same(r, z)
        assert r["conserved_source"], axis
    # Even without sparsification conjugate paths must pair correctly.
    same(solve([0, 1, 0], source=False, selection_rules=False),
         solve([0, 0, 1], source=False))


@pytest.mark.parametrize("size,ring", [(3, False), (4, True)])
def test_rotated_transition_count(size, ring):
    m = glc.model(field=[0., 0., 0. if ring else .3])
    sites = [m.add_spin(.5) for _ in range(size)]
    for i in range(size if ring else size-1):
        m.add_exchange(sites[i], sites[(i+1) % size], [0], 1.)
    m.add_exchange(sites[-1], sites[0], [1], .2)
    c = strong(m, blocks=[sites], order=3, betas=[1.])
    c.add_observable("z", glc.spin("z"))
    r = c.run(threads=1)
    assert r["conserved_source"]
    # Loose bound across eigensolvers. The regression used >50 million.
    assert sum(row["closed_paths"] for row in r["supports"]) < 2_000_000


def test_resolved_tiny_gap_and_weak_terms():
    # A small physical gap can be thermally resolved even when another
    # level is much further away. Tiny entries in the unrotated input
    # must survive in both the interaction and the observable.
    gap = 1.e-20
    q = np.diag([0., gap, 1.])
    m = glc.model()
    m.add_local(q, {"Q": q}, v=q)
    c = strong(m, order=2, betas=[1/gap])
    c.add_observable("q", glc.onsite([q]))
    r = c.run()
    p = 1/(1+math.e)
    close(r.log_partition().series(index=0).coefficients,
          [math.log1p(math.exp(-1)), -p, p*(1-p)/2])
    close(r.expectation("q").coefficients[0][0]/gap, p)
    close(r.susceptibility("q").coefficients[0][0]/gap, p*(1-p))


def test_rotated_tiny_transitions():
    # Low doublet eigenvalues are +/-e*sqrt(1+lambda**2). The distant
    # spectator in V and Q must not suppress the transition between them.
    e = 1.e-20
    h = np.array([[0., e, 0.], [e, 0., 0.], [0., 0., 1.]])
    v = np.diag([e, -e, 1.])
    m = glc.model()
    m.add_local(h, {"Q": v}, v=v)
    c = strong(m, order=2, betas=[1/e])
    c.add_observable("q", glc.onsite([v]))
    r = c.run()
    assert not r["conserved_source"]
    close(r.log_partition().coefficients[2][0], math.tanh(1)/2)
    close(r.susceptibility("q").coefficients[0][0]/e, math.tanh(1))


@pytest.mark.parametrize("weak", ["source", "perturbation", "pair"])
def test_weak_rotated_element_in_one_input(weak):
    # H0 has ordinary gaps. Only one input has a tiny physical entry.
    # The high spectator is exponentially empty. The low pair contributes
    # chi = e**2*tanh(beta) and log Z[2] = beta*chi/2.
    e = 1.e-20
    h = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 20.]])
    v = np.diag([e, -e, 1.])
    m = glc.model()
    a = m.add_local(h, {"Q": v if weak == "pair" else np.eye(3)},
                    v=v if weak == "perturbation" else np.zeros_like(v))
    if weak == "pair":
        b = m.add_local(h, {"I": np.eye(3)})
        m.add_product(a, "Q", b, "I", [0])
    c = strong(m, order=2, betas=[50.])
    if weak == "source":
        c.add_observable("q", glc.onsite([v]))
        r = c.run()
        assert not r["conserved_source"]
        close(r.susceptibility("q").coefficients[0][0]/e**2, 1.)
    else:
        close(c.run().log_partition().coefficients[2][0]/e**2, 25.)


def test_weak_symmetry_breaking_with_rotated_blocks():
    # The ZZ term and a much smaller symmetry-breaking term share the
    # same support. The small term is the only cause of this response.
    m = glc.model(field=[.3, 0, 0])
    a, b = m.add_spin(.5), m.add_spin(.5)
    m.add_exchange(a, b, [0], [[0, 0, 0], [0, 0, 0], [1.e-20, 0, 1.]])
    def solve(method):
        c = strong(m, order=1, betas=[2.], algorithm=method)
        c.add_observable("q", glc.spin("z", weights=[1., 0.]))
        return c.run().expectation("q").coefficients[1][0]
    y = solve("dense")
    assert y != 0
    close(solve("paths")/y, 1.)
    close(solve("zeeman")/y, 1.)


def test_progress_waits_for_completed_traces():
    m, blocks = dimers(False)
    def solve(callback, **limits):
        c = strong(m, order=3, blocks=blocks, betas=[.6, 2.], limits=limits)
        c.add_observable("z", glc.spin("z"))
        return c.run(threads=2 if glc.has_openmp else 1, progress=callback)
    events = []
    record = lambda n, count: events.append((n, count))
    r = solve(record)
    assert events == [(1, 1), (2, 1), (3, 1)]
    same(r, solve(None))
    events.clear()
    # Enumeration fits. The two-link support is too large for the trace.
    with pytest.raises(RuntimeError, match="max_states"):
        solve(record, max_states=16)
    assert events == [(1, 1)]
    def stop(*event):
        raise LookupError("stop tracing")
    with pytest.raises(LookupError, match="stop tracing"):
        solve(stop)


def test_linked_chain_and_supercell():
    def build(n, infinite=False, image=0):
        m = glc.model()
        pairs = []
        for _ in range(n):
            a, b = m.add_spin(.5), m.add_spin(.5)
            m.add_exchange(a, b, [image], 1.)
            pairs.append([a, b.at([image])])
            if len(pairs) > 1:
                m.add_exchange(last, a, [-image], .31)
            last = b
        if infinite:
            m.add_exchange(last, pairs[0][0], [1-image], .31)
        c = strong(m, order=3, temperatures=[.24, .78, 1.], blocks=pairs)
        c.add_observable("z", glc.spin("z"))
        return c.run()["coefficients"]
    one, two = build(1, True), build(2, True, 1)
    three, four = build(3), build(4)
    for name in one:
        close(np.array(one[name])*2, two[name])
        close(np.subtract(four[name], three[name]), one[name])


def test_existing_hte_and_gapped_ground():
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[.8, .13, 0], [-.11, .6, 0], [0, 0, .33]])
    hte = glc.high_temperature(m, order=6)
    c = strong(m, order=4, betas=[.1, .8, 2])
    for calc in [hte, c]:
        calc.add_observable("q", glc.spin([.5, .7, -.4]))
    ht, r = hte.run(), c.run()
    for k in range(5):
        for i, beta in enumerate(r.betas):
            p = ht.series("log_partition_per_cell").coefficients[k]*beta**k
            close(r.log_partition().coefficients[k][i], p)
            close(r.energy().coefficients[k][i], -k*p/beta)
            close(r.heat_capacity().coefficients[k][i], k*(k-1)*p)
            close(r.susceptibility("q").coefficients[k][i],
                  ht.series("susceptibility_per_cell").coefficients[k+1]*beta**(k+1))
    # A loop (and disconnected proper supports) matters at order four.
    for bilayer in [False, True]:
        m, blocks = dimers(bilayer)
        cold = strong(m, order=5, blocks=blocks, betas=65.).run()
        ground = glc.local_product(m, blocks=blocks, order=5).run()
        for x in (cold.energy(), cold.free_energy()):
            close(x.series(index=0).coefficients, ground.series("energy_per_cell").coefficients)
        close(cold.heat_capacity().coefficients, 0)


def test_triangle_with_nonzero_means():
    m = glc.model(field=[.07, .03, .11])
    a, b, c = [m.add_spin(.5) for _ in range(3)]
    for i, j in [(a, b), (b, c), (c, a)]:
        m.add_exchange(i, j, [0], [[.3, .2, .05], [0, .1, .07], [.06, -.2, .15]])
    def solve(method):
        z = strong(m, order=3, betas=[.1, .88], algorithm=method)
        z.add_observable("q", glc.spin([.1, .5, .7]))
        return z.run()
    r = solve("paths")
    assert not r["odd_bridges"] and not r["conserved_source"]
    assert abs(r.log_partition().coefficients[1][1]) > 1e-6
    same(r, solve("dense"))


def test_grid_and_round_trip(tmp_path):
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5)
    m.add_exchange(a, b, [0], 1)
    c = strong(m, blocks=[[a, b]], order=4, betas=[2., 0., 2., 1.4])
    c.add_observable("z", glc.spin("z"))
    with pytest.raises(ValueError):
        c.add_observable("v", glc.spin("x"))
    r = c.run()
    assert r["unique_betas"] == 3
    assert r.temperatures == (.5, None, .5, 1/1.4)
    assert r.free_energy().evaluate(.2)[1] is None
    assert r.energy().series(index=2).variable == "lambda"
    assert r.susceptibility("z").evaluate(.3)[1] == 0
    assert r.energy(per="site").evaluate(.8, order=0)[2] == r.energy().evaluate(1)[0]/2
    close(r.entropy().evaluate(1)[1], math.log(4))
    for rows in r["coefficients"].values():
        close(np.array(rows[1:])[:, [0, 2, 3]].astype(float), 0.)
    with pytest.raises(ValueError):
        r.free_energy().series(index=1)
    with pytest.raises(ValueError):
        r.susceptibility("other")
    with pytest.raises(ValueError):
        r.entropy().evaluate(.1, order=5)
    path = tmp_path / "series.json"
    r.save(path)
    assert glc.Result.load(path) == glc.experimental.StrongCouplingResult.load(path) == r
    raw = json.loads(path.read_text())
    raw["coefficients"]["entropy"].pop()
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        glc.Result.load(path)


def test_optional_cluster_count():
    m, blocks = dimers(False)
    opts = dict(order=3, betas=[.25, 2.], blocks=blocks)
    reference = strong(m, **opts).run()
    for cap in (None, 1000):
        same(strong(m, limits={"max_clusters": cap}, **opts).run(), reference)


def test_refusals():
    m, blocks = dimers(False)
    for options in [{}, {"betas": []}, {"betas": [-1]}, {"temperatures": [0]},
                    {"betas": [.1], "temperatures": [1.]}, {"betas": math.inf}]:
        with pytest.raises(ValueError):
            strong(m, order=1, **options)
    for key, bound in [("max_local_workspace_bytes", 2048), ("max_states", 15),
                       ("max_support_workspace_bytes", 128), ("max_clusters", 1)]:
        for method in ("paths", "dense"):
            with pytest.raises((ValueError, RuntimeError), match=key):
                strong(m, order=3, blocks=blocks, betas=1., algorithm=method,
                       limits={key: bound}).run()
    c = strong(m, order=2, betas=1., blocks=blocks)
    for field in ("arithmetic", "algorithm", "typo"):
        cfg = c.request()
        cfg["expansion"][field] = "quad" if field == "arithmetic" else "bogus"
        with pytest.raises(ValueError):
            glc.run(cfg)
    cfg = c.request()
    cfg["observable"] = {"kind": "components", "components": [
        {"a": 0, "b": 0, "delta": [1], "left": "S0.z", "right": "S0.z"}]}
    with pytest.raises(ValueError, match="block-local"):
        glc.run(cfg)


def xx_coefficients(beta, n):
    """Thermodynamic limit from the two free bands, independent of GLC.

    At power n the momentum dependence is a polynomial in cos(k) of
    degree at most n, so the n+1 equally spaced points integrate it exactly.
    """
    import mpmath as mp
    with mp.workdps(55):
        b = mp.mpf(beta)
        def mul(x, y):
            return [sum(x[k]*y[j-k] for k in range(j+1)) for j in range(n+1)]

        def integrand(k):
            # y = beta*sqrt(1 + 2 lambda cos k + lambda^2)/2
            y = [b/2]
            a = [1, 2*mp.cos(k), 1] + [0]*n
            for j in range(1, n+1):
                y.append((a[j]*b*b/4 - sum(y[i]*y[j-i] for i in range(1, j)))/b)
            z, s = [mp.cosh(y[0])], [mp.sinh(y[0])]
            for j in range(1, n+1):
                z.append(sum(i*y[i]*s[j-i] for i in range(1, j+1))/j)
                s.append(sum(i*y[i]*z[j-i] for i in range(1, j+1))/j)
            z[0] += 1
            inv = [1/z[0]]
            for j in range(1, n+1):
                inv.append(-sum(z[i]*inv[j-i] for i in range(1, j+1))/z[0])
            p = [mp.log(2*z[0])]
            for j in range(1, n+1):
                p.append(sum(i*z[i]*inv[j-i] for i in range(1, j+1))/j)
            return [p, [-x/b for x in mul(mul(y, s), inv)], mul(mul(y, y), inv),
                    [b*x for x in inv]]

        avg = sum(np.array(integrand(2*mp.pi*j/(n+1)), dtype=object)
                  for j in range(n+1))/(n+1)
        return np.asarray(avg, dtype=float)


def test_xx_infinite_chain():
    pytest.importorskip("mpmath")
    xx = np.diag([1., 1., 0.])
    m, blocks = dimers(False, xx, xx)
    c = strong(m, blocks=blocks, order=6, betas=[.2, 1., 5., 20.])
    c.add_observable("z", glc.spin("z"))
    r = c.run()
    for i, beta in enumerate(r.betas):
        close([x.series(index=i).coefficients for x in
               [r.log_partition(), r.energy(), r.heat_capacity(), r.susceptibility("z")]],
              xx_coefficients(beta, r.order))



@pytest.mark.skipif(not glc.has_openmp, reason="requires OpenMP")
def test_serial_retry_after_parallel_admission():
    m, blocks = dimers(False)
    c = strong(m, blocks=blocks, order=3, betas=[.2, .4])
    c.add_observable("z", glc.spin("z"))
    reference = c.run(threads=1)
    cfg = c.request()
    cfg["limits"] = {"max_local_workspace_bytes":
                     max(x["workspace_bytes"] for x in reference["supports"])}
    retry = glc.run(cfg, threads=3)
    assert sum(x["serial_retries"] for x in retry["supports"]) > 0
    same(reference, retry)


def test_disconnected_and_infinite_temperature_limits():
    def islands(count):
        model = glc.model()
        for _ in range(count):
            a = model.add_local(np.diag([0, 1]), {"p": np.diag([0, 1])}, v=np.eye(2))
            b = model.add_local(np.diag([0, 1]), {"p": np.diag([0, 1])})
            model.add_product(a, "p", b, "p", [0], .6)
        calc = strong(model, order=4, betas=[0., .4, 2.])
        calc.add_observable("p", glc.onsite([np.diag([0, 1])]*(2*count)))
        return calc.run()

    a, b = islands(1), islands(2)
    for name, x in a["coefficients"].items():
        close(np.asarray(x)[:, 1:].astype(float)*2,
              np.array(b["coefficients"][name])[:, 1:].astype(float))
    close(a.energy().series(index=0).coefficients, [1., 1.15, 0, 0, 0])
    close(a.expectation("p").series(index=0).coefficients, [1., 0, 0, 0, 0])


def zeeman_chain(spin, field=(0., 0., 1.3)):
    m = glc.model(field=list(field))
    a = m.add_spin(spin)
    m.add_exchange(a, a, [1], [[.31, .05, .06], [-.03, -.25, .05], [.04, -.07, .14]])
    return m


@pytest.mark.parametrize("spin,order", [(.5, 4), (1., 3), (1.5, 3), (3., 2)])
def test_zeeman_auto_chain(spin, order, tmp_path):
    m = zeeman_chain(spin)
    def solve(threads=1, **kw):
        c = strong(m, order=order, betas=[.08, 1., 3., 1.], **kw)
        c.add_observable("q", glc.spin([.31, .19, .71]))
        return c.run(threads=threads)
    r = solve()
    assert r["input"]["expansion"]["algorithm"] == "auto"
    assert r["algorithm"] == "zeeman" and not r["conserved_source"]
    assert all(x["ladder_paths"] and x["spin_traces"] for x in r["supports"][1:])
    assert solve(algorithm="zeeman")["coefficients"] == r["coefficients"]
    if glc.has_openmp:
        assert solve(threads=3)["coefficients"] == r["coefficients"]
    ref = solve(algorithm="paths")
    assert ref["algorithm"] == "paths"
    same(r, ref)
    path = tmp_path / "ladder.json"
    r.save(path)
    assert glc.Result.load(path) == r


@pytest.mark.parametrize("seed", [341, 440])
def test_zeeman_unequal_gaps_and_moment(seed):
    # Tilted axes, site overrides, reversed bonds, a closed loop and mixed S.
    rng = np.random.default_rng(seed)
    m = glc.model(field=[.2, -.1, .31], mu_b=.82)
    a = m.add_spin(.5, field=[0, 0, 0])
    b = m.add_spin(1., g=np.eye(3)+.1*rng.normal(size=(3, 3)))
    c = m.add_spin(.5, field=[.4, -.02, -.6])
    for i, j in [(a, c), (c, b), (b, a)]:
        m.add_exchange(i, j, [0], .23*rng.normal(size=(3, 3)))
    def solve(method):
        x = strong(m, order=3, betas=[.1, .93, 2.3], algorithm=method)
        x.add_observable("q", glc.moment([.4, -.2, .6], weights=[.2, .9, -.6]))
        return x.run(threads=1)
    r = solve("auto")
    assert r["algorithm"] == "zeeman"
    same(r, solve("paths"))
    same(r, solve("dense"))


def test_zeeman_conserved_and_explicit_sources():
    m = glc.model(field=[0., 0., -.91])
    a, b = m.add_spin(2.), m.add_spin(1.5)
    m.add_exchange(a, b, [0], [[.3, -.07, 0], [.07, .3, 0], [0, 0, .19]])
    def solve(**limits):
        c = strong(m, order=4, limits=limits, temperatures=[.24, 1., 12.])
        c.add_observable("z", glc.spin("z"))
        return c.run()
    r = solve()
    assert r["algorithm"] == "zeeman" and r["conserved_source"]
    explicit = solve(thermal_scalar_sources=False)
    assert not explicit["conserved_source"]
    same(r, explicit)


def test_zeeman_auto_fallback():
    onsite = glc.model(field=[0, 0, 1.])
    a = onsite.add_spin(1, onsite=np.diag([0, 1e-23, 0]))
    onsite.add_exchange(a, a, [1], .03)
    dimer, blocks = dimers(False)
    raw = glc.model()
    raw.add_local(np.diag([0, 1., 2.]), {"I": np.eye(3)})
    matrix = zeeman_chain(.5)
    for m, opts in [(onsite, {}), (dimer, dict(blocks=blocks)), (raw, {}), (matrix, {})]:
        def solve(**kw):
            c = strong(m, order=2, betas=1., **kw, **opts)
            if m is matrix:
                c.add_observable("q", glc.onsite([np.eye(2)]))
            return c.run()
        r = solve()
        assert r["algorithm"] == "paths"
        same(r, solve(algorithm="paths"))
        with pytest.raises(ValueError, match="zeeman"):
            solve(algorithm="zeeman")


def test_zeeman_large_spin_and_workspace():
    # No spin cutoff in the packed representation. All 101 initial levels
    # contribute even though the relative paths fit in a few bits.
    h = .07
    m = glc.model(field=[0., 0., h])
    a, b = m.add_spin(50), m.add_spin(1.5)
    m.add_exchange(a, b, [0], .01)
    r = strong(m, order=2, betas=[0., .82]).run()
    assert r["algorithm"] == "zeeman"
    def mean(s):
        z = np.arange(-s, s+1)
        w = np.exp(.82*h*z)
        return w @ z / w.sum()
    close(r.log_partition().coefficients[1], [0., -.82*.01*mean(50)*mean(1.5)])
    for key, bound in [("max_local_workspace_bytes", 100), ("max_states", 403)]:
        with pytest.raises(RuntimeError, match=key):
            strong(m, order=2, betas=[1.], limits={key: bound}).run()


def test_zeeman_chain_order_six():
    # At zero temperature the polarized state is isolated. Compare all
    # the virtual processes with the separate ground-state spin solver.
    m = zeeman_chain(1.5)
    betas = [30., 34., 40., 46.]
    r = strong(m, order=6, betas=betas).run(threads=1)
    assert r["algorithm"] == "zeeman"
    ground = glc.high_field(m, order=6).run(threads=1)
    # This is an asymptotic check. There is a residual thermal tail
    # and cancellation of terms growing as beta**6 in the logarithm.
    for k in range(len(betas)):
        for values in (r.energy(), r.free_energy()):
            np.testing.assert_allclose(values.series(index=k).coefficients,
                                       ground.series("energy_per_cell").coefficients,
                                       atol=5e-12, rtol=0.)


def test_zeeman_xy_chain_exact_pressure():
    # Infinite-chain free fermions. At order n the pressure integrand
    # is a trigonometric polynomial of degree at most n, so n+1 equally
    # spaced momenta integrate each coefficient exactly. Extract the
    # Taylor series by a discrete Cauchy integral around zero coupling.
    order = 8
    field, jx, jy = 1.3, .71, -.23
    m = glc.model(field=[0., 0., field])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], np.diag([jx, jy, 0.]))
    betas = [.7, 2.]
    r = strong(m, order=order, betas=betas).run(threads=1)
    assert r["algorithm"] == "zeeman" and r["odd_bridges"]
    assert sum(s["skipped"] for s in r["supports"]) == 4
    k = np.arange(order+1)*2*np.pi/(order+1)
    for radius in (.64, .8):
        x = radius*np.exp(2j*np.pi*np.arange(64)/64)[:, None]
        sq = (field + x*(jx+jy)*np.cos(k)/2)**2 + (x*(jx-jy)*np.sin(k)/2)**2
        for b, beta in enumerate(betas):
            pressure = np.log(2*np.cosh(beta*np.sqrt(sq)/2)).mean(axis=1)
            coeff = np.fft.fft(pressure)[:order+1]/(len(x)*radius**np.arange(order+1))
            close(r.log_partition().series(index=b).coefficients, coeff)


def test_zeeman_empty_field_and_overrides_on_fallback():
    m = zeeman_chain(1., field=[0., 0., 0.])
    r = strong(m, order=4, betas=[.32, 1.]).run()
    assert r["algorithm"] == "zeeman"
    same(r, strong(m, order=4, betas=[.32, 1.], algorithm="paths").run())
    m = glc.model(field=[.8, .11, .02])
    a = m.add_spin(.5, field=[.12, -.3, .1])
    b = m.add_spin(1.)
    m.add_exchange(a, b, [0], .3)
    kw = dict(order=2, betas=[.7, .98], blocks=[[a, b]])
    r = strong(m, **kw).run()
    assert r["algorithm"] == "paths"
    same(r, strong(m, algorithm="paths", **kw).run())


@pytest.mark.parametrize("method", ["paths", "zeeman"])
@pytest.mark.parametrize("probe", ["tilted", "charge", None])
def test_general_thermal_bridges(method, probe):
    # All four supports have nonvanishing one-point functions. Distinguish
    # a link used twice from merely having one geometric link on the graph.
    m = zeeman_chain(.5)
    if probe == "charge":
        m = glc.model(field=[0., 0., .91])
        a = m.add_spin(.5)
        m.add_exchange(a, a, [1], [[.3, -.07, 0], [.07, .3, 0], [0, 0, .19]])
    def solve(workers=1, **limits):
        c = strong(m, order=4, betas=[0., .21, 1., 3., .21], algorithm=method, limits=limits)
        if probe:
            c.add_observable("q", glc.spin("z" if probe == "charge" else [.3, -.4, .71]))
        return c.run(threads=workers)
    r = solve()
    assert r["algorithm"] == method and not r["odd_bridges"]
    assert r["conserved_source"] == (probe == "charge")
    # At order <=4, two distinct links admit 11, 12, 21, 13 and 31.
    # 22 has no eligible split. All monomials on longer chains do.
    assert [s["bridge_monomials"] for s in r["supports"]] == [0, 0, 5, 4, 1]
    assert not any(s["bridge_retries"] for s in r["supports"])
    if probe != "charge":
        assert r["supports"][4]["bridge_splits"] > 1
        assert sum(s["fragment_cache_hits"] for s in r["supports"]) > 0
    direct = solve(thermal_bridge_responses=False)
    assert not any(s["bridge_splits"] for s in direct["supports"])
    for other in (direct, solve(thermal_scalar_sources=False, thermal_bridge_responses=False)):
        for key, values in r["coefficients"].items():
            close(np.asarray(values, float), np.asarray(other["coefficients"][key], float))
    if glc.has_openmp:
        assert solve(3)["coefficients"] == r["coefficients"]


@pytest.mark.parametrize("method", ["paths", "zeeman"])
def test_thermal_bridge_budget(method):
    # The fragment cache is optional. A tight cap must still admit the
    # direct evaluation and a genuine workspace violation must still fail.
    def run(**limits):
        return strong(zeeman_chain(.5), order=4, betas=[.2, 1., 3.], algorithm=method,
                      limits=limits).run(threads=1)
    direct = run(thermal_bridge_responses=False)
    cap = max(s["workspace_bytes"] for s in direct["supports"])
    retry = run(max_local_workspace_bytes=cap)
    assert any(s["bridge_retries"] for s in retry["supports"])
    assert max(s["workspace_bytes"] for s in retry["supports"]) <= cap
    same(retry, direct)
    with pytest.raises((RuntimeError, ValueError), match="max_local_workspace_bytes"):
        run(max_local_workspace_bytes=512)


def test_thermal_bridge_adjoint_factors():
    # Neither factor is Hermitian. Only the assembled link and its
    # adjoint together may be split. An onsite perturbation stays local.
    m = glc.model()
    a = np.array([[.3, .5+.27j], [0, .21]])
    b = np.diag([.1, .6, .3])+np.triu(np.ones((3, 3)), 1)*.31j
    ops = [a, b, a]
    q = [x+x.conj().T for x in ops]
    s, t, u = [m.add_local(np.diag(np.arange(len(x))*.32), {"e": x, "d": x.conj().T},
                           v=.17*q[i] if i == 1 else None)
               for i, x in enumerate(ops)]
    for i, j in [(s, t), (t, u)]:
        m.add_product(i, "e", j, "e", [0], .31+.2j)
        m.add_product(i, "d", j, "d", [0], .31-.2j)
    def run(method, enabled=True):
        calc = strong(m, order=4, betas=[.13, .51, 3.], algorithm=method,
                      limits={"thermal_bridge_responses": enabled})
        calc.add_observable("q", glc.onsite(q))
        return calc.run(threads=1)
    r = run("paths")
    assert r["supports"][3]["bridge_monomials"] == 4
    same(r, run("paths", False))
    same(r, run("dense"))


@pytest.mark.parametrize("method", ["paths", "zeeman"])
def test_thermal_bridge_loop_with_tail(method):
    # One closed triangle and a pendant edge. At full support only that
    # edge is a bridge, even though each of the four bonds occurs once.
    rng = np.random.default_rng(723)
    m = glc.model(field=[.08, -.23, .71])
    a, b, c, d = [m.add_spin(.5, [i/4]) for i in range(4)]
    for i, j in ((a, b), (b, c), (c, a), (d, c)):
        m.add_exchange(i, j, [0], .26*rng.normal(size=(3, 3)))
    def run(algorithm, enabled=True):
        return strong(m, order=4, betas=[.1, 1., 2.], algorithm=algorithm,
                      limits={"thermal_bridge_responses": enabled}).run(threads=1)
    r = run(method)
    assert r["supports"][4]["bridge_monomials"] == 1
    assert r["supports"][3]["bridge_monomials"] == 12  # 3 trees, 0 on the cycle
    same(r, run(method, False))
    same(r, run("dense"))

# Two time-connected components have complex amplitudes, even for a
# Hermitian observable. Include directed bonds, fields and both kinds of
# sources. The fourth site is a pendant so the open-fragment case is hit.
@pytest.mark.parametrize("method", ["paths", "zeeman"])
@pytest.mark.parametrize("charge,unequal", [(True, False), (False, True), (False, False)])
def test_two_crossings(method, charge, unequal):
    rng = np.random.default_rng(461)
    m = glc.model(field=[0, 0, .8])
    sites = [m.add_spin(.5, [i/4], **(
        {"field": [.21*i, -.08, .64]} if unequal else {})) for i in range(4)]
    for i, j in [(1, 0), (1, 2), (2, 0), (3, 2)]:
        v = [[.27, -.31, 0], [.31, .27, 0], [0, 0, -.43]] if charge else rng.normal(size=(3,3))*.19
        m.add_exchange(sites[i], sites[j], [0], v)

    def calc(algorithm, cuts=False, polynomial=False, workers=1, **kw):
        c = strong(m, order=4, betas=[0., .03, 1.2, .03, 4.], algorithm=algorithm,
                   limits=dict(thermal_two_cuts=cuts, thermal_dense_supports=polynomial, **kw))
        c.add_observable("a", glc.spin("z" if charge else [.71, -.3, .32]))
        return c.run(threads=workers)
    direct = calc(method)
    same(direct, calc("dense"))
    cut = calc(method, "force")
    assert cut["conserved_source"] == charge
    assert cut["supports"][2]["double_cuts"] > 0
    assert cut["supports"][3]["loop_cuts"] > 0
    assert cut["supports"][4]["loop_cuts"] > 0 or charge
    assert sum(s["arc_pairs"] for s in cut["supports"]) > 0
    same(cut, direct)
    polynomial = calc(method, False, "force")
    assert polynomial["supports"][3]["dense_supports"] > 0
    assert not polynomial["supports"][4]["dense_supports"]
    same(polynomial, direct)
    if charge:
        # A conserved total charge need not commute with either endpoint.
        same(cut, calc(method, "force", thermal_scalar_sources=False))
    if glc.has_openmp:
        for r, a, b in [(cut, "force", False), (polynomial, False, "force")]:
            assert r["coefficients"] == calc(method, a, b, 3)["coefficients"]


def test_two_crossings_complex_factors():
    # Sum of products with no separately Hermitian input factors.
    m = glc.model()
    rng = np.random.default_rng(77)
    sites, probes = [], []
    for i, energies in enumerate([[0., .8], [0., .6, .6+1e-14], [0., 0.]]):
        d = len(energies)
        x = .2*(rng.normal(size=(d,d)) + 1j*rng.normal(size=(d,d)))
        sites.append(m.add_local(np.diag(energies), {"x": x, "y": x.conj().T},
                                 v=x+x.conj().T if i == 0 else None, position=[i/3]))
        probes.append(1j*(x-x.conj().T))
    for i, j in [(0, 1), (2, 1), (0, 2)]:
        m.add_product(sites[i], "x", sites[j], "x", [0], .2+.4j)
        m.add_product(sites[i], "y", sites[j], "y", [0], .2-.4j)
    def run(algorithm="paths", **limits):
        c = strong(m, order=4, betas=[.2, 1., 8.], algorithm=algorithm, limits=limits)
        c.add_observable("q", glc.onsite(probes))
        return c.run(threads=1)
    a = run(thermal_two_cuts="force")
    assert sum(s["loop_cuts"] for s in a["supports"])
    same(a, run(thermal_two_cuts=False, thermal_dense_supports=False))
    same(a, run(thermal_dense_supports="force"))
    same(a, run("dense"))


def test_dense_subsets_and_mixed_dispatch():
    # Fourth order on this square includes both disjoint opposite edges
    # and products of overlapping child supports.
    rng = np.random.default_rng(134)
    m = glc.model(field=[.12, .03, .52])
    s = [m.add_spin(.5, [i/4]) for i in range(4)]
    for i in range(4):
        m.add_exchange(s[i], s[i-1], [0], rng.normal(size=(3,3))*.37)
    def solve(**limits):
        return strong(m, order=4, betas=[0., .2, 4.], limits=limits).run(threads=1)
    direct = solve(thermal_two_cuts=False, thermal_dense_supports=False)
    dense = solve(thermal_dense_supports="force")
    cut = solve(thermal_two_cuts="force")
    assert all(t["dense_supports"] == t["graphs"] for t in dense["supports"][1:4])
    assert cut["supports"][4]["loop_cuts"] == 1
    same(dense, direct)
    same(cut, direct)


def test_automatic_support_selection():
    # Same dimensions and order, different assembled branching factors.
    rng = np.random.default_rng(9)
    m = glc.model()
    def site():
        x = rng.normal(size=(4,4))*.12
        return m.add_local(np.diag([0,0,.6,.6]), {"x": x+x.T})
    a, b = site(), site()
    m.add_product(a,"x",b,"x",[0])
    def run(grid, **limits):
        return strong(m,order=6,betas=grid,limits=limits).run(threads=1)
    auto = run([.8])
    assert auto["supports"][1]["dense_supports"] == 1
    same(auto, run([.8], thermal_dense_supports="off"))
    # Sparse interactions of the same dimensions should stay direct.
    m = glc.model()
    a,b = (m.add_local(np.diag([0,0,.6,.6]), {"x": np.eye(4)}) for _ in range(2))
    m.add_product(a,"x",b,"x",[0])
    assert run([.8])["supports"][1]["dense_supports"] == 0
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        run([.8], thermal_dense_supports="force", max_local_workspace_bytes=100000)
    for name in ("thermal_two_cuts","thermal_dense_supports"):
        with pytest.raises(ValueError, match=name):
            run([.8], **{name: "maybe"})
    with pytest.raises(ValueError, match="force both"):
        run([.8], thermal_dense_supports="force", thermal_two_cuts="force")
    with pytest.raises(ValueError, match="no eligible"):
        run([.8], thermal_two_cuts="force")


@pytest.mark.parametrize("algorithm", ["zeeman","paths"])
def test_double_cut_budget(algorithm):
    m = zeeman_chain(.5)
    def calc(mode, **kw):
        return strong(m, betas=[.1, 1.], order=4, algorithm=algorithm,
                      limits=dict(thermal_dense_supports=False, thermal_bridge_responses=False,
                                  thermal_two_cuts=mode, **kw)).run(threads=1)
    direct = calc(False)
    limit = max(s["workspace_bytes"] for s in direct["supports"])
    # With the one-crossing rule disabled, 12 and 21 join 22.
    assert calc("force")["supports"][2]["double_cuts"] == 3
    same(calc("auto", max_local_workspace_bytes=limit), direct)
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        calc("force", max_local_workspace_bytes=512)


def test_auto_two_cut_admission_and_rank():
    # Disallow dense replacement to isolate the cut decision. Five
    # independent dense products on each link have many matrix-unit
    # channels when decomposed after assembling the interaction.
    rng = np.random.default_rng(45)
    def trial(d, factors, mode, betas=(.4,), **extra):
        m = glc.model()
        ops = {}
        for k in range(factors):
            z = rng.normal(size=(d, d)) + 1j*rng.normal(size=(d, d))
            ops[str(k)] = (z+z.conj().T)/(5*d)
        a, b, c = (m.add_local(np.diag([0]*(d-1)+[1]), ops, position=[i/3])
                   for i in range(3))
        for i,j in [(a,b), (b,c)]:
            for name in ops:
                m.add_product(i, name, j, name, [0])
        req = strong(m, order=4, betas=list(betas), algorithm="paths",
                     limits=dict(thermal_dense_supports=False, thermal_two_cuts=mode, **extra))
        return req.run(threads=1)
    state = rng.bit_generator.state
    direct = trial(3, 1, False)
    rng.bit_generator.state = state
    auto = trial(3, 1, True)
    assert auto["supports"][2]["double_cuts"]
    same(auto, direct)
    # Joining two arcs is a one-time cost even for a long beta grid.
    grid = np.arange(32)/16
    rng.bit_generator.state = state
    many = trial(3, 1, True, grid)
    assert many["supports"][2]["double_cuts"] == auto["supports"][2]["double_cuts"]
    rng.bit_generator.state = state
    same(many, trial(3, 1, False, grid))
    budget = max(s["workspace_bytes"] for s in direct["supports"])
    rng.bit_generator.state = state
    retry = trial(3, 1, True, max_local_workspace_bytes=budget)
    assert retry["supports"][2]["bridge_retries"] == 1
    same(retry, direct)
    state = rng.bit_generator.state
    high = trial(5, 5, True)
    stats = high["supports"][2]
    assert stats["cut_channel_skips"] > 0 and stats["max_cut_channels"] > 16
    assert stats["cut_skips"] == sum(stats[f"cut_{why}_skips"] for why in ("work", "channel", "memory"))
    assert high["supports"][2]["double_cuts"] == 0
    rng.bit_generator.state = state
    same(high, trial(5, 5, False))


@pytest.mark.parametrize("method", ["paths", "zeeman"])
def test_proved_zero_subgraphs_share_storage(method):
    # With graph reuse off, an order-four plaquette has four proper
    # three-edge children that are proved zero. The plaquette survives.
    m = glc.model(glc.unit_cell([1, 0], [0, 1]))
    a = m.add_spin(.5)
    for shift in ([1, 0], [0, 1]):
        m.add_exchange(a, a, shift, 1.)
    grid = [i/16 for i in range(64)] + [.5, .25]

    def run(**limits):
        c = strong(m, order=4, betas=grid, algorithm=method,
                   limits=dict(local_graphs=False, **limits))
        return c.run(threads=1)

    r = run(max_support_workspace_bytes=1 << 20)
    stats = r["supports"]
    assert [s["graphs"] for s in stats[1:]] == [2, 6, 22, 88]
    assert [s["skipped"] for s in stats[1:]] == [0, 0, 22, 87]
    unit = stats[4]["coefficient_bytes"]
    assert unit > 0 and [s["coefficient_bytes"] for s in stats] == [0, 2*unit, 6*unit, 0, unit]
    assert any(r.log_partition().coefficients[4])
    same(r, run(selection_rules=False))
    with pytest.raises((ValueError, RuntimeError), match="max_support_workspace_bytes"):
        run(max_support_workspace_bytes=1 << 20, selection_rules=False)
    with pytest.raises((ValueError, RuntimeError), match="max_support_workspace_bytes"):
        run(max_support_workspace_bytes=1 << 15)


@pytest.mark.parametrize("hole", [False, True])
def test_rotated_compact_factor_certificate(hole):
    # Both local transitions to level 2 survive. Their product can be
    # below the cleanup threshold. A local mask alone would restore it.
    weak = 2*math.sqrt(np.finfo(np.longdouble).eps) if hole else .3
    m = glc.model()
    h = np.array([[.1, .2j, 0], [-.2j, .1, 0], [0, 0, .41]])
    x = np.diag([1., 1., weak])
    y = np.array([[0., .3, 0], [.3, 0, 0], [0, 0, 0]])
    sites = [m.add_local(h, {"x": x, "y": y}, position=[i/3]) for i in range(3)]
    for i, a in enumerate(sites):
        b = sites[(i+1) % 3]
        m.add_product(a, "x", b, "x", [0], .31)
        m.add_product(a, "y", b, "y", [0], .8)

    def solve(method="paths", threads=1, **limits):
        c = strong(m, order=4, betas=[0., .23, 2., 8.1, .23], algorithm=method, limits=limits)
        c.add_observable("q", glc.onsite([y]*3))
        return c.run(threads=threads)

    r = solve(thermal_two_cuts="force")
    loop = r["supports"][3]
    assert loop["loop_cuts"] > 0 and loop["max_input_factors"] == 2
    if hole:
        assert loop["factor_mismatches"] == loop["corrected_links"] > 0
        assert loop["compact_links"] and not loop["matrix_unit_links"]
        off = solve(thermal_two_cuts="force", thermal_compact_corrections=False)
        old = off["supports"][3]
        assert old["factor_mismatches"] == old["matrix_unit_links"] > 0
        assert not old["compact_links"]
        same(r, off)
    else:
        assert loop["certified_links"] == loop["compact_links"] > 0
        assert loop["max_cut_channels"] == 2 and not loop["matrix_unit_links"]
    same(r, solve(thermal_two_cuts=False, thermal_bridge_responses=False,
                  thermal_dense_supports=False))
    same(r, solve("dense"))
    if glc.has_openmp:
        assert r["coefficients"] == solve(threads=3, thermal_two_cuts="force")["coefficients"]



@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 7])
def test_rotated_unequal_blocks_and_channel_counts(count):
    m = glc.model()
    sites = []
    for i, d in enumerate((count+2, count+3, count+2)):
        h = np.diag(np.arange(d)*.35).astype(complex)
        h[:2, :2] = [[.1, .2j], [-.2j, .1]]
        ops = {"0": np.diag([1., 1.]+[.3]*(d-2))}
        for k in range(1, count):
            a = np.zeros((d, d), complex)
            a[k-1, k] = .3 if k == 1 else .35j
            a[k, k-1] = a[k-1, k].conjugate()
            ops[str(k)] = a
        sites.append(m.add_local(h, ops, position=[.25*i]))
    for i, j in [(1, 0), (1, 2), (0, 2)]:
        for name in ops:
            m.add_product(sites[i], name, sites[j], name, [0], .25)

    def run(mode):
        c = strong(m, order=3, betas=[0., .2, 1., 2., .2], algorithm="paths",
                   limits=dict(thermal_two_cuts=mode, thermal_dense_supports=False))
        return c.run(threads=1)

    cut = run("force")
    stats = cut["supports"][3]
    assert stats["loop_cuts"] == 1 and stats["certified_links"] == 2
    assert stats["max_cut_channels"] == count
    same(cut, run("off"))


@pytest.mark.parametrize("method", ["paths", "zeeman"])
@pytest.mark.parametrize("field", [0., 1.e-14, .12])
def test_antiunitary_bridges_and_broken_field(method, field):
    m = glc.model(field=[.3*field, field, -.7*field])
    a, b, c = [m.add_spin(s, [i/3]) for i, s in enumerate((.5, 1, .5))]
    rng = np.random.default_rng(337)
    m.add_exchange(a, b, [0], .23*rng.normal(size=(3, 3)))
    m.add_exchange(c, b, [0], .19*rng.normal(size=(3, 3)))

    def run(n, algorithm=method, measured=False, **limits):
        calc = strong(m, order=n, betas=[0., .13, 1.25, 3.], algorithm=algorithm, limits=limits)
        if measured:
            calc.add_observable("q", glc.spin([.4, .2, .6]))
        return calc.run(threads=1)

    r = run(3)
    assert r["antiunitary_bridges"] == r["odd_bridges"] == (field == 0.)
    assert r["supports"][2]["skipped"] == int(not field)
    off = run(3, thermal_time_reversal=False)
    assert not off["antiunitary_bridges"] and not off["odd_bridges"]
    same(r, off)
    same(r, run(3, "dense"))
    if field:
        return
    # Once-used bridges vanish. A doubled pair does not, nor does a
    # source derivative on each detached component.
    pair = run(4)
    assert pair["supports"][2]["skipped"] == 0
    same(pair, run(4, "dense"))
    response = run(2, measured=True)
    assert not response["antiunitary_bridges"]
    assert response["supports"][2]["skipped"] == 0
    same(response, run(2, "dense", measured=True))


@pytest.mark.parametrize("broken", [None, "endpoint", "reference", "onsite"])
def test_antiunitary_complex_matrix_blocks(broken):
    # Signed conjugation without any spin metadata or level reversal.
    m = glc.model()
    sites = []
    rng = np.random.default_rng(913)
    for i, d in enumerate([2, 3, 4]):
        def draw():
            return rng.normal(size=(d, d))*.1
        phases = (1j)**(np.arange(d) % 2)
        phase = np.outer(phases, phases.conj())
        a, b = draw(), draw()
        h = (a+a.T)*phase
        x = 1j*(b-b.T)*phase
        v = None
        if broken == "endpoint":
            x[0, 0] += 1.e-16
        if broken == "reference":
            h += .03*x
        if broken == "onsite":
            v = .06*x
        sites.append(m.add_local(h, {"A": x}, position=[i/3], v=v))
    for i in (0, 2):
        m.add_product(sites[i], "A", sites[1], "A", [0], -.7)

    def run(method="paths", **limits):
        return strong(m, order=3, betas=[0., .21, 2.7], algorithm=method,
                      limits=limits).run(threads=1)

    r = run()
    assert r["antiunitary_bridges"] == (broken is None)
    assert not run(selection_rules=False)["antiunitary_bridges"]
    same(r, run("dense"))
    same(r, run(thermal_time_reversal=False, thermal_bridge_responses=False))


def test_rotated_repair_complex_slices():
    # Removing the weak x weak joint transition leaves both constituent
    # transitions active. Single-bridge traces need Hermitian slices,
    # while a loop can use the complex slice and its adjoint separately.
    m = glc.model()
    h = np.diag([.1, .1, .41, .63]).astype(complex)
    h[0, 1], h[1, 0] = .2j, -.2j
    weak = float(2*np.sqrt(np.finfo(np.longdouble).eps))
    x = np.diag([1., 1., .33, -.41]).astype(complex)
    x[2, 3], x[3, 2] = 1j*weak, -1j*weak
    y = np.zeros_like(x)
    y[0, 1] = y[1, 0] = .3
    y[0, 2] = y[2, 0] = .2
    y[1, 3], y[3, 1] = .15j, -.15j
    a = [m.add_local(h, {"x": x, "y": y}, position=[i/3]) for i in range(3)]
    for i, j in [(1, 0), (1, 2), (0, 2)]:
        m.add_product(a[i], "x", a[j], "x", [0], .31)
        m.add_product(a[i], "y", a[j], "y", [0], .8)

    def run(algorithm="paths", threads=1, **limits):
        if algorithm == "paths":
            limits["thermal_two_cuts"] = "force"
        c = strong(m, order=3, betas=[0., .23, 2., .23], algorithm=algorithm, limits=limits)
        return c.run(threads=threads)

    r = run(threads=3 if glc.has_openmp else 1)
    two, loop = r["supports"][2:4]
    assert two["corrected_links"] and loop["corrected_links"]
    assert two["matrix_unit_links"] == loop["matrix_unit_links"] == 0
    assert loop["loop_cuts"] == 1
    # Leave enough room for subtraction but not a shared repair cache.
    small = run(max_support_workspace_bytes=65536)
    assert small["supports"][3]["corrected_links"]
    same(r, small)
    units = run(thermal_compact_corrections=False)
    assert units["supports"][3]["matrix_unit_links"]
    same(r, units)
    same(r, run("dense"))
