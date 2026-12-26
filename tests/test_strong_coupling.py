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
        close(coeffs, b["coefficients"][name])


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
