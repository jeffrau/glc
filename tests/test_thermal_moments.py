"""Thermal moments checked against independent finite spectral sums."""
import math
from itertools import product
import pytest
import glc

X, Y, Z = [1,0,0], [0,1,0], [0,0,1]
AXES = dict(x=glc.spin(X), y=glc.spin(Y), z=glc.spin(Z))
J = [[.4, .1, .07], [-.16, -.23, .12], [.06, -.08, .55]]
B = [[0., .7, .07], [-.2, .13, .12], [.06, -.08, .35]]
FIELD = [.16, -.18, .33]



@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("mode", ["floating", "quad"])
def test_spin_in_field(backend, mode, tmp_path):
    if mode == "quad" and not glc.has_quad:
        pytest.skip("quad disabled")
    m = glc.model()
    m.add_spin(.5, field=[0, 0, 2])
    c = glc.high_temperature(m, order=6, backend=backend, arithmetic=mode)
    c.add_frequency_moments(AXES, powers=[4, 0, 1, 2, 3])
    c.add_static_structure_factor(AXES)
    c.add_observable("z", AXES["z"])
    r = c.run()
    assert r.frequency_moment("z", 0).coefficients == pytest.approx(r.variance("z").coefficients)
    assert r.expectation("z").coefficients[1] == .5
    f = tmp_path/"m.json"
    r.save(f)
    r = glc.Result.load(f)
    for k in range(5):
        a = [0, 1, 0, -1/3, 0, 2/15, 0]
        b = [1] + [0]*6
        if k % 2:
            a, b = b, a
        xx = r.frequency_moment("x", k)
        assert xx.variable == "beta" and xx.order == 6
        assert xx.coefficients == pytest.approx([v*2**k/4 for v in b])
        assert r.frequency_moment("x", k, "y").coefficients == pytest.approx(
            [1j*v*2**k/4 for v in a])
        assert r.frequency_moment({"x": 1, "y": 1j}, k).coefficients == pytest.approx(
            [(v-u)*2**k/2 for v, u in zip(b, a)])
        zz = r.frequency_moment_at("z", k, connected=False)
        assert zz.variable == "beta"
        assert zz.coefficients == pytest.approx([.25 if not k else 0]+[0]*6)


def spectral(h, order):
    # Taylor expand exact eigenstate populations, independent of commutators.
    import numpy as np
    e, u = np.linalg.eigh(h)
    w = np.array([(-e)**p / math.factorial(p) for p in range(order+1)])
    z = w.sum(axis=1)

    def average(x):
        y = w @ x
        for n in range(order+1):
            y[n] = (y[n] - z[1:n+1] @ y[:n][::-1])/z[0]
        return y

    def moment(a, b, k):
        a, b = (u.conj().T @ op @ u for op in (a, b))
        m = average((a.conj()*b*(e[:, None]-e[None, :])**k).sum(axis=0))
        if k == 0:
            m -= np.convolve(average(a.diagonal()).conj(), average(b.diagonal()))[:order+1]
        return m
    return moment


def test_complex_spin_and_bond_spectrum():
    # At most 2 thermal + 2 commutator + 2 probe edges. No winding at L=7.
    np = pytest.importorskip("numpy")
    length, order = 7, 2
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    link = cell.bond(a, a, [1])
    m = glc.model(cell, spin=.5, field=FIELD)
    m.add_exchange(link, J)
    probes = dict(x=glc.spin(X), y=glc.spin(Y), B=glc.bond_operator([link], B))
    calc = glc.high_temperature(m, order=order)
    calc.add_frequency_moments(probes, powers=[0,1,2])
    r = calc.run(threads=2 if glc.has_openmp else 1)

    spin = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])/2
    def embed(site, op):
        return np.kron(np.eye(2**(length-1-site)), np.kron(op, np.eye(2**site)))
    ops = [[embed(i, s) for s in spin] for i in range(length)]
    def bond(i, t):
        return sum(t[j][k]*ops[i][j] @ ops[(i+1) % length][k] for j, k in product(range(3), repeat=2))
    h = sum(bond(i, J) - sum(f*s for f, s in zip(FIELD, ops[i])) for i in range(length))
    moment = spectral(h, order)
    for q in (0, 2/7, -2/7):
        phase = np.exp(2j*np.pi*q)
        # Probe centers are the actual lattice site and the oriented bond midpoint.
        fourier = [sum(phase**i*s[j] for i, s in enumerate(ops)) for j in (0, 1)]
        fourier.append(sum(phase**i * np.exp(1j*np.pi*q) * bond(i, B) for i in range(length)))
        for (x, a), (y, b) in product(zip(probes, fourier), repeat=2):
            for k in range(3):
                v = r.frequency_moment(x, k, y, momentum=[q])
                assert v.coefficients == pytest.approx(moment(a,b,k)/length, abs=1e-13, rel=0)


def test_local_levels():
    pytest.importorskip("numpy")
    h = [[0, .1, 0], [.1, 0, 0], [0, 0, .7]]
    a = [[0, 1j, .1], [-1j, 1, 0], [.1, 0, -.2]]
    m = glc.model()
    i = m.add_local(h, {"q": a})
    c = glc.high_temperature(m, order=5)
    c.add_frequency_moments({"q": glc.operator(i,"q")}, powers=[4])
    r = c.run()
    assert r.frequency_moment("q", 4, per="cell").coefficients == pytest.approx(
        spectral(h, 5)(a, a, 4), abs=1e-14)
    with pytest.raises(ValueError, match="not requested"):
        r.frequency_moment("q", 0)


def test_chain_paths_and_pruning():
    m = glc.model()
    i = m.add_spin(.5)
    m.add_exchange(i, i, [1], 1)
    q = {"z": glc.spin([0,0,1])}
    c = glc.frequency_moments(m, order=4)
    c.add_observable(q)
    inf = c.run()
    baseline = None
    for opts in ({}, dict(thermal_graphs=False, selection_rules=False, sector_blocks=False,
                          thermal_defer_sources=False)):
        c = glc.high_temperature(m, order=2, limits=opts)
        c.add_frequency_moments(q, powers=[1, 2, 4])
        r = c.run()
        results = []
        for k in [1,2,4]:
            for p in [0, .125, .5]:
                values = r.frequency_moment("z", k, momentum=[p]).coefficients
                assert values[0] == pytest.approx(inf.frequency_moments("z",momentum=[p])[k])
                if not p:
                    assert values == pytest.approx([0]*3, abs=1e-14)
                results.extend(values)
        if baseline is not None:
            assert results == pytest.approx(baseline, abs=1e-14)
        baseline = results


def test_errors():
    m = glc.model()
    m.add_spin(.5, field=[1,0,0])
    q = dict(z=glc.spin([0,0,1]))
    c = glc.high_temperature(m,order=3)
    for bad in ([], [1,1], [True], [-1], [1.0], [30]):
        with pytest.raises(ValueError):
            c.add_frequency_moments(q, powers=bad)
    c.add_frequency_moments(q, powers=[3])
    with pytest.raises(ValueError):
        c.add_frequency_moments(q, powers=[0])
    for calc in (glc.high_field(m, order=3), glc.high_temperature(m, order=3, arithmetic="rational")):
        with pytest.raises(ValueError):
            calc.add_frequency_moments(q, powers=[0])
    for bad in ([1,1], [-1], [], [30], [True]):
        cfg = c.request()
        cfg["thermal_frequency_moments"]["powers"] = bad
        with pytest.raises((ValueError, RuntimeError)):
            glc.run(cfg)
