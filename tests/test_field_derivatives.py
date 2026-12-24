"""Nonlinear thermal response to one source, including repeated insertions."""
from fractions import Fraction as F
from math import factorial

import pytest
import glc

X, Z = [1, 0, 0], [0, 0, 1]
ZZ = [[0, 0, 0], [0, 0, 0], [0, 0, -1]]
WORKERS = 2 if glc.has_openmp else 1
EXACT = pytest.mark.skipif(not glc.has_exact, reason="GMP unavailable")
ROUTES = [("spin", "floating"), ("local", "floating"),
          pytest.param("spin", "rational", marks=EXACT)]


def check(row, expected, tol=2e-13):
    assert row.variable == "beta" and row.order + 1 == len(expected)
    if isinstance(row, glc.ExactSeries):
        assert row.coefficients == tuple(expected)
    else:
        assert row.coefficients == pytest.approx(tuple(map(float, expected)), abs=tol, rel=0)


def single():
    m = glc.model()
    m.add_spin(.5)
    return m


@pytest.mark.parametrize("backend,arithmetic", ROUTES)
@pytest.mark.parametrize("half", [True, False])
def test_one_spin_all_powers_and_round_trip(backend, arithmetic, half, tmp_path):
    # Derivatives at zero of log(2 cosh(beta*s/2)).
    calc = glc.high_temperature(single(), order=8, field_order=8, backend=backend,
                                arithmetic=arithmetic, limits=dict(thermal_half_powers=half))
    calc.add_observable("z", glc.spin(Z))
    result = calc.run()
    path = tmp_path / "field.json"
    result.save(path)
    saved = glc.Result.load(path)
    for r in [result, saved]:
        assert r["field_order"] == 8
        for k, value in enumerate([0, F(1, 4), 0, F(-1, 8), 0, F(1, 4), 0, F(-17, 16)], 1):
            check(r.field_derivative("z", k), [0]*k + [value] + [0]*(8-k))
        check(r.expectation("z"), [0]*8)
        check(r.susceptibility("z"), [0, F(1, 4)] + [0]*6)


@pytest.mark.parametrize("backend,arithmetic", ROUTES)
def test_ising_chain_four_distinct_sites(backend, arithmetic):
    # H=-sum sigma_i sigma_(i+1)/4 and Q=sum sigma_i. The transfer matrix
    # gives M=sinh(x)/sqrt(exp(-beta)+sinh(x)^2), x=beta*s.
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], ZZ)
    calc = glc.high_temperature(m, order=9, field_order=6, backend=backend,
                                arithmetic=arithmetic, symmetry=glc.has_spglib)
    calc.add_observable("q", glc.spin([0, 0, 2]))
    r = calc.run(threads=WORKERS)
    for k, weights in [(2, [1]), (4, [1, -3]), (6, [1, -30, 45])]:
        expected = [0]*k + [sum(w*F(2*i+1, 2)**p for i, w in enumerate(weights))/factorial(p)
                            for p in range(10-k)]
        check(r.field_derivative("q", k), expected)
    for k in (1, 3, 5):
        check(r.field_derivative("q", k), [0]*10)
    assert r.get("bridge_response_kernels", 0) == 0


@EXACT
@pytest.mark.parametrize("axis,exchange", [
    (X, ZZ),
    (Z, [[2, 0, 0], [0, 2, 0], [0, 0, 0]]),
    (X, [[1, 0, 0], [0, -1, 0], [0, 0, 2]]),
])
def test_exact_reconstructs_every_field_value(axis, exchange):
    # An independent physical-field trace at N+1 distinct fields determines
    # the polynomial through degree N. Keep a nonzero background as well.
    n = 7

    def chain(s):
        m = glc.model(field=[u*s+v for u, v in zip(axis, [0, 0, 1])])
        a = m.add_spin(.5)
        m.add_exchange(a, a, [1], exchange)
        return m

    def calculate(field_order, **limits):
        c = glc.high_temperature(chain(0), order=n, arithmetic="rational",
                                 field_order=field_order, limits=limits)
        c.add_observable("a", glc.spin(axis))
        return c.run()

    r = calculate(n)
    full = calculate(n, exact_kernel="gmp", thermal_half_powers=False, sector_blocks=False,
                     thermal_graphs=False, thermal_defer_sources=False, selection_rules=False)
    assert full["series"] == r["series"]
    normal = calculate(2)
    for key in normal.series_names:
        assert normal["series"][key] == r["series"][key]
    for k in (1, 2):
        check(normal.field_derivative("a", k), r.field_derivative("a", k).coefficients)
    rows = [r.log_partition()] + [r.field_derivative("a", k) for k in range(1, n+1)]
    for s in range(-3, 5):
        direct = glc.high_temperature(chain(s), order=n, arithmetic="rational").run()
        check(direct.log_partition(), [sum(row.coefficients[j]*s**k/factorial(k)
                                            for k, row in enumerate(rows)) for j in range(n+1)])


@pytest.mark.parametrize("backend,arithmetic", ROUTES)
@pytest.mark.parametrize("source_only", [True, False])
def test_bond_source(backend, arithmetic, source_only):
    # The entire Hamiltonian is (a-s)Q. A link can be absent from H.
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    link = cell.bond(a, a, [1])
    m = glc.model(cell, spin=.5)
    m.add_exchange(link, 1)
    n = 6
    ref = glc.high_temperature(m, order=n, arithmetic=arithmetic).run().log_partition()
    if source_only:
        m = glc.model(cell, spin=.5)
        m.add_exchange(link, 0)
    c = glc.high_temperature(m, order=n, field_order=n, backend=backend, arithmetic=arithmetic)
    c.add_observable("exchange", glc.bond_operator(link, 1))
    r = c.run()
    for k in range(1, n+1):
        check(r.field_derivative("exchange", k),
              [0]*k + [(-1)**k * (factorial(i)//factorial(i-k)) * ref.coefficients[i]
                       * int(not source_only or i == k) for i in range(k, n+1)])


@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("half", [True, False])
def test_noncommuting_complex_dimer_against_eigenvalues(backend, half):
    np = pytest.importorskip("numpy")
    j = [[.3, .2, -.1], [.1, -.5, .12], [-.19, -.05, .63]]
    field = [.2, -.3, .4]
    axis = [.3, .44, -.24]
    m = glc.model(field=field)
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], j)
    order = 7
    c = glc.high_temperature(m, order=order, field_order=5, backend=backend,
                             limits=dict(thermal_half_powers=half))
    c.add_observable("m", glc.spin(axis, weights=[1, -2]))
    r = c.run()
    spins = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])/2
    left, right = (np.array([np.kron(s, np.eye(2)) for s in spins]),
                   np.array([np.kron(np.eye(2), s) for s in spins]))
    h = sum(j[i][k]*left[i]@right[k] for i in range(3) for k in range(3))
    h -= sum(v*t for v, t in zip(field, left+right))
    q = sum(v*t for v, t in zip(axis, left-2*right))
    assert np.linalg.norm(h@q-q@h) > .1

    # Reconstruct derivatives by projecting log Z(beta,s) onto powers of s
    # on a complex circle. Orders <= N have source degree <= N.
    phases = np.exp(2j*np.pi*np.arange(16)/16)
    logs = []
    for s in phases:
        e = np.linalg.eigvals(-h+s*q)
        z = [np.mean(e**i)/factorial(i) for i in range(order+1)]
        log = [0]
        for i in range(1, order+1):
            log.append(z[i] - sum(k*log[k]*z[i-k] for k in range(1, i))/i)
        logs.append(log)
    for k in range(1, 6):
        expected = factorial(k)*np.mean(np.array(logs)*phases[:, None]**(-k), axis=0)
        assert np.max(np.abs(expected.imag)) < 2e-13
        check(r.field_derivative("m", k, per="cell"), expected.real)
        check(r.field_derivative("m", k), expected.real/2)


def test_matrix_site_and_background_odd_orders():
    m = glc.model()
    a = m.add_local([[0, 0, 0], [0, 1, 0], [0, 0, 3]],
                    {"q": [[0, 1, 0], [1, 1, 0], [0, 0, 1]]})
    c = glc.high_temperature(m, order=6, field_order=5)
    c.add_observable("mix", glc.operator(a, "q"))
    r = c.run()
    with pytest.raises(ValueError, match="per='cell'"):
        r.field_derivative("mix", 4)
    # The 2x2 block has eigenvalues (1 +/- sqrt(5))/2 and the last is 1.
    assert r.field_derivative("mix", 3, per="cell").coefficients[3] == pytest.approx(-11/27)


def test_composite_and_mixed_spin_match_unblocked_trace():
    def build(blocked):
        m = glc.model(field=[.1, .24, -.2])
        if blocked:
            pair = glc.block()
            a, b = pair.add_spin(1), pair.add_spin(.5, position=[.5])
            pair.add_exchange(a, b, .7)
            m.add_site(pair)
        else:
            a, b = m.add_spin(1), m.add_spin(.5, [.5])
            m.add_exchange(a, b, [0], .7)
        return m

    def evaluate(m, degree):
        c = glc.high_temperature(m, order=7, field_order=degree)
        c.add_observable("q", glc.spin([.2, .3, .4], weights=[1, -2]))
        return c.run()

    reference = evaluate(build(False), 5)
    for degree in (3, 4, 5):
        r = evaluate(build(True), degree)
        for k in range(1, degree+1):
            check(r.field_derivative("q", k), reference.field_derivative("q", k).coefficients)


@pytest.mark.parametrize("backend", ["spin", "local"])
def test_derivative_budget_and_independent_covariance(backend):
    def calculate(budget):
        c = glc.high_temperature(single(), order=6, field_order=4, backend=backend,
                                 limits={"max_local_workspace_bytes": budget})
        c.add_observable("x", glc.spin(X))
        return c

    with pytest.raises((RuntimeError, ValueError), match="workspace"):
        # Enough for the local operator, insufficient for its field powers.
        calculate(256).run()
    c = calculate(2**20)
    c.add_covariances()
    r = c.run()
    check(r.field_derivative("x", 4), [0, 0, 0, 0, F(-1, 8), 0, 0])
    assert r.variance("x").coefficients == pytest.approx([.25] + [0]*6)


def test_invalid_and_legacy_requests():
    m = single()
    for k in [False, -1, 0, 1, 2.5, 5]:
        with pytest.raises(ValueError, match="field_order"):
            glc.high_temperature(m, order=4, field_order=k)
    c = glc.high_temperature(m, order=4, field_order=4)
    with pytest.raises(ValueError, match="single"):
        c.request()
    with pytest.raises(ValueError, match="single"):
        c.add_observable(glc.cartesian_spins())
    c.add_observable("z", glc.spin(Z))
    cfg = c.request()
    for k in [1, 5, False, 3.5, "4"]:
        bad = c.request()
        bad["expansion"]["field_order"] = k
        with pytest.raises((ValueError, RuntimeError), match="field_order"):
            glc.run(bad)
    with pytest.raises((ValueError, RuntimeError), match="field_order"):
        glc.run(dict(cfg, expansion=dict(kind="high_field", field_order=4)))
    with pytest.raises((ValueError, RuntimeError), match="field_order"):
        glc.run(dict(model=cfg["model"], expansion=cfg["expansion"],
                     observables=list(glc.magnetic_moments())))
    old = glc.high_temperature(m, order=4)
    old.add_observable("z", glc.spin(Z))
    assert "field_order" not in old.request()["expansion"]
    r = old.run()
    check(r.field_derivative("z", 2), [0, 0, F(1, 4), 0, 0])
    with pytest.raises(KeyError):
        r.field_derivative("typo", 2)
    for k in (0, 3, True):
        with pytest.raises(ValueError):
            r.field_derivative("z", k)


@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("degree", [2, 4])
def test_full_power_response_energy_units(backend, degree):
    # Both the power trace and its source derivatives can vanish for this
    # tilted pair. The coefficient at beta^n and source degree p scales as
    # J^(n-p) when the field direction is held fixed.
    def solve(unit, half, arithmetic="floating"):
        m = glc.model(field=[unit, 2*unit, 0])
        a, b = m.add_spin(1), m.add_spin(1, [.5])
        m.add_exchange(a, b, [0], [[0, 0, 0], [0, 0, 0], [0, 0, unit]])
        c = glc.high_temperature(m, order=8, field_order=degree, backend=backend,
                                 arithmetic=arithmetic, limits={"thermal_half_powers": half})
        c.add_observable("x", glc.spin("x"))
        r = c.run(threads=1)
        rows = [r.log_partition()] + [r.field_derivative("x", p) for p in range(1, degree+1)]
        return [z / unit**max(0, n-p) for p, row in enumerate(rows)
                for n, z in enumerate(row.coefficients)]

    ref = pytest.approx(solve(1., True), rel=3e-11, abs=2e-13)
    assert solve(1e4, False) == ref
    if glc.has_quad:
        assert solve(1e4, False, "quad") == ref
