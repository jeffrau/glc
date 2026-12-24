"""Unitary quantum Fisher information. All momenta use reciprocal lattice units."""
import math
from fractions import Fraction

import pytest
import glc


def chain(spin=.5, exchange=1):
    m = glc.model()
    a = m.add_spin(spin)
    m.add_exchange(a, a, [1], exchange)
    return m


GRAPH = {"algorithm": "abstract_graphs"}
EXACT = dict(GRAPH, arithmetic="rational")
QUAD = pytest.param({"arithmetic": "quad"},
                    marks=pytest.mark.skipif(not glc.has_quad, reason="quad disabled"))
WORKERS = 2 if glc.has_openmp else 1
ROUTES = [{"backend": "spin"}, {"backend": "local"}, QUAD, GRAPH]
if glc.has_exact:
    ROUTES.append(EXACT)


@pytest.mark.parametrize("route", ROUTES)
def test_conservation_staggered_and_response(route, tmp_path):
    p = {"z": glc.spin("z")}
    c = glc.high_temperature(chain(), order=6, **route)
    c.add_quantum_fisher_information(p)
    c.add_expectation(p)
    c.add_covariances()
    c.add_susceptibility("z", spatial=True)
    r = c.run(threads=WORKERS)
    path = tmp_path / "fisher.json"
    r.save(path)
    r = glc.Result.load(path)
    assert r.qfi("z").coefficients == pytest.approx([0]*7, abs=2e-14)
    staggered = r.qfi("z", momentum=[.5])
    assert staggered.variable == "beta"
    values = [Fraction(x) for x in ("0", "0", "1/2", "1/8", "-19/96", "-25/384", "1991/23040")]
    assert staggered.coefficients == pytest.approx(values, abs=3e-14)
    real = [r.qfi_at("z", delta=[d]).coefficients for d in range(-6, 7)]
    for n in range(7):
        assert sum((-1)**i*v[n] for i, v in enumerate(real)) == pytest.approx(values[n], abs=3e-14)
    # The Kubo series has order N-1. Dividing by beta costs one more order.
    var = r.quantum_variance("z", momentum=[.5])
    assert var.coefficients == pytest.approx([0, 0, 1/24, 1/96, -13/1920], abs=3e-14)
    if route == EXACT:
        assert staggered.coefficients == tuple(values)
        assert var.coefficients[-1] == Fraction(-13, 1920)


@pytest.mark.parametrize("backend", ["spin", "local"])
def test_single_spin_exact_sld_and_commuting_source(backend):
    m = glc.model(field=[0, 0, 2])
    m.add_spin(.5)
    c = glc.high_temperature(m, order=12, backend=backend)
    c.add_quantum_fisher_information({"x": glc.spin("x"), "y": glc.spin("y"), "z": glc.spin("z")})
    r = c.run(threads=1)
    # tanh(beta)^2 for a transverse spin, exactly zero longitudinally.
    assert r.qfi("x").coefficients == pytest.approx(
        [0, 0, 1, 0, -2/3, 0, 17/45, 0, -62/315, 0, 1382/14175, 0, -21844/467775])
    assert r.qfi("z").coefficients == pytest.approx([0]*13, abs=2e-17)
    assert not any(r.qfi("x", "y").coefficients)


def spectral(np, h, n):
    # Direct Lehmann sum. Divide by the sum of the two Boltzmann series
    # before summing, then divide once by the full partition function.
    e, u = np.linalg.eigh(h)
    p = np.array([[(-v)**k/math.factorial(k) for k in range(n+1)] for v in e])

    def divide(a, b):
        out = a[:n+1].copy()
        for k in range(n+1):
            out[k] = (out[k] - b[1:k+1] @ out[:k][::-1])/b[0]
        return out

    def evaluate(a, b):
        aa, bb = (u.conj().T @ op @ u for op in (a, b))
        row = np.zeros(n+1, complex)
        for (i, j), v in np.ndenumerate(aa.conj()*bb):
            diff = p[i] - p[j]
            row += 2*v*divide(np.convolve(diff, diff), p[i]+p[j])
        return divide(row, p.sum(axis=0))

    return evaluate


@pytest.mark.parametrize("route", [{"backend": "spin"}, {"backend": "local"}, QUAD,
                                   {"algorithm": "abstract_graphs"}])
def test_split_traces_with_dm_field_and_bond(route):
    np = pytest.importorskip("numpy")
    x = np.array([[0, 1], [1, 0]])/2
    y = np.array([[0, -1j], [1j, 0]])/2
    z = np.diag([.5, -.5])
    eye = np.eye(2)
    h = (.35*np.kron(x, x) + .21*np.kron(y, y) + .4*np.kron(z, z)
         + .7*(np.kron(x, y) - np.kron(y, x)) - 1.1*(np.kron(eye, z) + np.kron(z, eye)))
    n = 8
    exact = spectral(np, h, n)
    m = glc.model(field=[0, 0, 1.1])
    a, b = m.add_spin(.5, [0]), m.add_spin(.5, [.5])
    link = m.add_exchange(a, b, [0], [[.35, .7, 0], [-.7, .21, 0], [0, 0, .4]])
    c = glc.high_temperature(m, order=n, **route)
    c.add_quantum_fisher_information({"x": glc.spin("x"), "y": glc.spin("y"),
                                      "B": glc.bond_operator(link.bond, [[0,0,1],[0,0,0],[0,0,0]])})
    c.add_frequency_moments({"x": glc.spin("x")}, powers=[2, 4, 6, 8])
    r = c.run(threads=1)
    if "algorithm" in route:
        assert r["kernel"] == "matrix_site_graph"
    for q in [0, .37, .5]:
        phase = np.exp(1j*math.pi*q)
        ax = np.kron(x, eye) + phase*np.kron(eye, x)
        ay = np.kron(y, eye) + phase*np.kron(eye, y)
        bond = np.exp(.5j*math.pi*q)*np.kron(x, z)
        for name, op in (("x", ax), ("y", ay), ("B", bond)):
            got = r.qfi("x", name, momentum=[q], per="cell")
            assert got.coefficients == pytest.approx(exact(ax, op), abs=3e-13)
        target = r.qfi("x", momentum=[q], per="cell").coefficients
        # At nonreciprocal momenta the raw ordered moments at q alone
        # give the wrong generator. Include both Hermitian quadratures.
        combined = np.zeros(n+1)
        for sign in (-1, 1):
            for k, factor in [(2, 1), (4, -1/6), (6, 17/720), (8, -31/10080)]:
                t = r.frequency_moment("x", k, momentum=[sign*q], per="cell")
                combined[k:] += factor*.5*np.array(t.coefficients[:n+1-k]).real
        assert target == pytest.approx(combined, abs=3e-13)
        mixed = r.qfi({"x": 2, "y": -1}, momentum=[q], per="cell")
        assert mixed.coefficients == pytest.approx(exact(2*ax-ay, 2*ax-ay), abs=3e-13)


@pytest.mark.parametrize("s", [.5, 1])
@pytest.mark.parametrize("diagonal", [[1, 1, 0], [2, -1, 3]])
def test_abstract_supports_and_shared_traces(s, diagonal):
    exchange = [[v if i == j else 0 for j in range(3)] for i, v in enumerate(diagonal)]
    m = chain(s, exchange)
    probes = {"u": glc.spin([1, -1, 2]), "v": glc.spin("y")}

    def solve(route, threads, share):
        c = glc.high_temperature(m, order=5, **route)
        c.add_quantum_fisher_information(probes)
        if share:
            c.add_static_structure_factor({"z": glc.spin("z")})
            c.add_frequency_moments({"other": glc.spin("x")}, powers=[1, 2])
        return c.run(threads=threads)

    ref = solve({}, 1, False)
    routes = [solve(GRAPH, 1, False), solve(GRAPH, WORKERS, True)]
    if glc.has_exact:
        routes.extend([solve(EXACT, 1, False), solve(EXACT, WORKERS, True)])
    for r in routes:
        assert r["algorithm"] == "abstract_graphs"
        for a, b in (("u", "v"), ("u", "u"), ("v", "v")):
            for d in range(-5, 6):
                assert r.qfi_at(a, b, delta=[d]).coefficients == pytest.approx(
                    ref.qfi_at(a, b, delta=[d]).coefficients, abs=3e-12, rel=1e-12)
            assert r.qfi(a, b, momentum=[.273]).coefficients == pytest.approx(
                ref.qfi(a, b, momentum=[.273]).coefficients, abs=3e-12, rel=1e-12)


def test_static_sum_rule_order_and_high_order_prefix():
    c = glc.high_temperature(chain(), order=7)
    c.add_observable("z", glc.spin("z"))
    c.add_covariances()
    c.add_susceptibility("z", spatial=True)
    r = c.run(threads=1)
    v = r.quantum_variance("z", momentum=[.5]).coefficients
    approx = [60*w + (32/3)*e for w, e in zip(v, [0, *r.energy.coefficients])]
    c = glc.high_temperature(chain(), order=12, **(EXACT if glc.has_exact else GRAPH))
    c.add_quantum_fisher_information({"z": glc.spin("z")})
    r = c.run(threads=1)
    f = r.qfi("z", momentum=[.5]).coefficients
    assert len(approx) == 6
    assert approx == pytest.approx(f[:6], abs=1e-13)
    assert f[-1] == pytest.approx(-302553509/28028436480, abs=3e-14)
    assert r.qfi("z").coefficients == pytest.approx([0]*13, abs=3e-14)


def test_ground_state_uses_symmetrized_variance():
    m = glc.model(field=[0, 0, 1])
    m.add_spin(.5)
    c = glc.high_field(m, order=3)
    with pytest.raises(ValueError, match="high_temperature"):
        c.add_quantum_fisher_information({"x": glc.spin("x")})
    c.add_static_structure_factor({"x": glc.spin("x"), "y": glc.spin("y")})
    r = c.run()
    assert r.qfi("x").coefficients == (1, 0, 0, 0)
    assert r.qfi("x").variable == "lambda"
    assert r.covariance("x", "y").coefficients[0].imag != 0
    assert not any(r.qfi("x", "y").coefficients)
    assert r.qfi_at("x").coefficients == r.qfi("x").coefficients


def test_qfi_request_contract():
    p = {"x": glc.spin("x")}
    invalid = [(chain(glc.classical_spin(3)), {})]
    if glc.has_exact:
        invalid.append((chain(), {"arithmetic": "rational"}))
    for m, kw in invalid:
        with pytest.raises(ValueError, match="QFI"):
            glc.high_temperature(m, order=3, **kw).add_quantum_fisher_information(p)
    c = glc.high_temperature(chain(), order=4)
    c.add_observable("x", glc.spin("z"))
    c.add_static_structure_factor(p)
    r = c.run()
    with pytest.raises(ValueError, match="matching"):
        r.quantum_variance("x")
    with pytest.raises(ValueError, match="add_quantum"):
        r.qfi("x")
    c.add_quantum_fisher_information(p)
    cfg = c.request()
    for key in ("max_states", "max_clusters", "max_support_workspace_bytes", "max_local_workspace_bytes"):
        with pytest.raises((RuntimeError, ValueError), match=key):
            glc.run(dict(cfg, limits={key: 1}))
    for spec in [{}, {"probes": []}, dict(cfg["quantum_fisher_information"], powers=[1])]:
        with pytest.raises(ValueError, match="Fisher|fisher"):
            glc.run(dict(cfg, quantum_fisher_information=spec))
    with pytest.raises(ValueError):
        glc.run(dict(cfg, expansion=dict(cfg["expansion"], kind="high_field")))


def test_degenerate_local_generator_and_shift():
    # The degenerate subspace and the diagonal parts contribute zero.
    # A separate isolated spin also cancels in the finite partition ratio.
    np = pytest.importorskip("numpy")
    h = np.diag([1., 1., 3.])
    probe = np.array([[0, 1, 1], [1, 1, 0], [1, 0, 1]])
    expected = spectral(np, h, 8)(probe, probe)
    for shift in (0, -1):
        m = glc.model()
        a = m.add_local((h+shift*np.eye(3)).tolist(), {"q": probe.tolist()})
        m.add_spin(.5, [.25], field=[.1, .2, .3])
        c = glc.high_temperature(m, order=8)
        c.add_quantum_fisher_information({"q": glc.operator(a, "q")})
        r = c.run(threads=1)
        with pytest.raises(ValueError, match="per='cell'"):
            r.qfi("q")
        assert r.qfi("q", per="cell").coefficients == pytest.approx(expected, abs=1e-13)


def test_classical_response_has_no_quantum_variance():
    c = glc.high_temperature(chain(glc.classical_spin(3)), order=4)
    c.add_observable("z", glc.spin("z"))
    c.add_covariances()
    c.add_susceptibility("z", spatial=True)
    with pytest.raises(ValueError, match="quantum thermal"):
        c.run().quantum_variance("z")
