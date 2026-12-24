"""Independent spectral traces, linked weights and equal-time conventions."""
from math import factorial

import pytest
import glc

MODES = ["floating"] + (["quad"] if glc.has_quad else [])
J = [[.4, .1, .07], [-.16, -.23, .12], [.06, -.08, .55]]
FIELD = [.16, -.18, .33]


def single():
    m = glc.model(field=[0, 0, 2])
    m.add_spin(.5)
    return m


@pytest.mark.parametrize("mode", MODES)
def test_transverse_spin_and_source_derivatives(mode, tmp_path):
    calc = glc.high_temperature(single(), order=6, arithmetic=mode, field_order=4)
    probes = {"x": glc.spin("x"), "z": glc.spin("z")}
    calc.add_cumulants(probes, orders=[6, 1, 4, 2])
    calc.add_observable("z", probes["z"])
    calc.add_static_structure_factor(probes)
    r = calc.run()
    path = tmp_path / "series.json"
    r.save(path)
    r = glc.Result.load(path)
    for k, value in [(1, 0), (2, .25), (4, -.125), (6, .25)]:
        s = r.cumulant("x", k)
        assert s.variable == "beta" and s.order == 6
        assert s.coefficients == pytest.approx([value] + [0]*6)
    for name in probes:
        assert r.cumulant(name, 2).coefficients == pytest.approx(r.variance(name).coefficients)
    for k in [1, 2, 4]:
        assert r.field_derivative("z", k).coefficients == pytest.approx(
            [0]*k + list(r.cumulant("z", k).coefficients[:-k]))
    if mode == "quad":
        assert r["arithmetic_significand_bits"] == 113
        assert len(r.to_decimal_dict()["series"]["cumulant_1_6_per_site"]["coefficients"]) == 7
    for args in [("missing", 2), ("z", 3)]:
        with pytest.raises(ValueError, match="not requested"):
            r.cumulant(*args)


def independent(h, m, n, k):
    # Two distinct spectral resolutions give a joint distribution of
    # projective measurement outcomes. Expand log(1+x) directly.
    import numpy as np
    e, u = np.linalg.eigh(h)
    a, v = np.linalg.eigh(m)
    weights = abs(u.conj().T @ v)**2 / len(h)
    pop = np.array([(-e)**r/factorial(r) for r in range(n+1)])
    src = np.array([a**j/factorial(j) for j in range(k+1)])
    x = pop @ weights @ src.T
    x[0, 0] = 0
    y = x.copy()
    term = x.copy()
    for p in range(2, n+k+1):
        nxt = np.zeros_like(y)
        for i, j in zip(*np.nonzero(x)):
            nxt[i:, j:] += term[:n+1-i, :k+1-j] * x[i, j]
        term = nxt
        y += (-1)**(p+1) * term / p
    y[0, 0] = np.log(len(h))
    return y * np.array([factorial(j) for j in range(k+1)])


def spins(s):
    import numpy as np
    z = np.arange(s, -s-1, -1)
    plus = np.diag(np.sqrt((s-z[1:])*(s+z[1:]+1)), 1)
    return np.array([(plus+plus.T)/2, (plus-plus.T)/2j, np.diag(z)])


@pytest.mark.parametrize("mode", MODES)
def test_mixed_spin_finite_cell(mode):
    np = pytest.importorskip("numpy")
    m = glc.model(field=FIELD)
    a = m.add_spin(1)
    b = m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], J)
    sa, sb = spins(1), spins(.5)
    aa, bb = np.kron(sa, np.eye(2)), np.kron(np.eye(3), sb)
    h = sum(J[i][j]*aa[i] @ bb[j] for i in range(3) for j in range(3))
    h -= sum(FIELD[i]*(aa[i]+bb[i]) for i in range(3))
    probes = {"dipole": glc.spin("y", weights=[.7, -.25]),
              "quad": glc.onsite([np.diag([1., .1, .4]).tolist(), [[0, .3], [.3, 0]]])}
    calc = glc.high_temperature(m, order=5, arithmetic=mode)
    calc.add_cumulants(probes, orders=[8, 1, 7, 2, 4, 6, 3, 5])
    r = calc.run()
    for name, op in [("dipole", .7*aa[1] - .25*bb[1]),
                     ("quad", np.kron(np.diag([1., .1, .4]), np.eye(2)) + .6*bb[0])]:
        expect = independent(h, op, 5, 8)
        assert r.log_partition(per="cell").coefficients == pytest.approx(expect[:, 0], abs=1e-11)
        for k in range(1, 9):
            for per, scale in [("site", .5), ("cell", 1)]:
                assert r.cumulant(name, k, per=per).coefficients == pytest.approx(
                    scale*expect[:, k], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 8])
def test_infinite_chain_against_open_interval_difference(n):
    np = pytest.importorskip("numpy")
    m = glc.model(field=FIELD)
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], J)
    calc = glc.high_temperature(m, order=n)
    calc.add_cumulants({"A": glc.spin([.2, .8, -.3])}, orders=[1, 2, 3, 4, 5, 6])
    r = calc.run()
    assert r["thermal_cumulants"]["tree_classes"] == 1
    assert r["thermal_cumulants"]["largest_trace_states"] == 2**n
    x, y, z = spins(.5)
    one = sum(t*s for t, s in zip(FIELD, [x, y, z]))
    link = sum(J[i][j]*np.kron(u, v) for i, u in enumerate([x, y, z])
               for j, v in enumerate([x, y, z]))
    h = q = np.zeros((1, 1))
    # E(L)-E(L-1) includes every connected interval up to length L once.
    for i in range(n+1):
        h = np.kron(h, np.eye(2)) - np.kron(np.eye(2**i), one)
        if i:
            h += np.kron(np.eye(2**(i-1)), link)
        q = np.kron(q, np.eye(2)) + np.kron(np.eye(2**i), .2*x+.8*y-.3*z)
        if i == n-1:
            prev = independent(h, q, n, 6)
    check = independent(h, q, n, 6) - prev
    for k in range(1, 7):
        assert r.cumulant("A", k).coefficients == pytest.approx(check[:, k], abs=4e-10, rel=4e-10)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_trees_loops_and_reversed_tensors(n):
    # The induced sets have triangles, so all possible spanning trees count.
    def measure(reverse, **limits):
        m = glc.model(field=FIELD)
        a = m.add_spin(.5)
        for step, factor in [(1, 1), (2, -.6)]:
            tensor = zip(*J) if reverse else J
            m.add_exchange(a, a, [-step if reverse else step],
                           [[factor*t for t in row] for row in tensor])
        c = glc.high_temperature(m, order=n, limits=limits)
        c.add_cumulants({"a": glc.moment([1, .3, .1]), "b": glc.spin("z")},
                        orders=[2, 3, 4, 6, 8])
        return c.run(threads=2 if glc.has_openmp and reverse else 1)

    ref = measure(False, selection_rules=False, thermal_graphs=False)
    assert ref["thermal_cumulants"]["tree_classes"] == 0
    for rev in [True, False]:
        r = measure(rev)
        assert r["thermal_cumulants"]["tree_classes"] > 1
        assert r.energy.coefficients == pytest.approx(ref.energy.coefficients, abs=1e-12)
        for name in ("a", "b"):
            for k in [2, 3, 4, 6, 8]:
                assert r.cumulant(name, k).coefficients == pytest.approx(
                    ref.cumulant(name, k).coefficients, abs=1e-11, rel=1e-11)


@pytest.mark.parametrize("orders", [[], [0], [33], [2, 2], [True], [1.2], "2", 2])
def test_order_validation(orders):
    c = glc.high_temperature(single(), order=3)
    with pytest.raises(ValueError):
        c.add_cumulants({"s": glc.spin("x")}, orders=orders)


def test_native_validation_and_limits():
    c = glc.high_temperature(single(), order=2)
    c.add_cumulants({"s": glc.spin("x")}, orders=[1])
    assert c.run().cumulant("s", 1).coefficients == pytest.approx([0]*3)
    for edit in [dict(orders=[True]), dict(orders=[4, 4]), dict(probes=[]),
                 dict(probes=[dict(kind="bond", name="b")]), dict(momentum=[0]),
                 dict(probes=[dict(name="a", kind="spin", direction=[1, 0, 0])]*2)]:
        req = c.request()
        req["thermal_cumulants"] = dict(req["thermal_cumulants"], **edit)
        with pytest.raises(ValueError):
            glc.run(req)
    for key in ("max_states", "max_support_workspace_bytes", "max_local_workspace_bytes"):
        req = c.request()
        req["limits"] = {key: 1}
        with pytest.raises((ValueError, RuntimeError), match="(limit|workspace|states|basis)"):
            glc.run(req)
    with pytest.raises(ValueError):
        glc.high_field(single(), order=2).add_cumulants({"x": glc.spin("x")}, orders=[2])


def test_reuse_and_thermodynamics_with_sublattices():
    cell = glc.unit_cell([1])
    a, b = cell.add_site([0]), cell.add_site([.5])
    m = glc.model(cell, spin=.5, field=FIELD)
    m.add_exchange(a, b, [0], J)
    m.add_exchange(b, a, [1], J)
    plain = glc.high_temperature(m, order=4).run()
    probes = dict(one=glc.spin("x", site=a), both=glc.spin("x"),
                  staggered=glc.spin("x", weights=[1, -1]))
    for reuse in [False, True]:
        c = glc.high_temperature(m, order=4, limits=dict(thermal_graphs=reuse))
        c.add_cumulants(probes, orders=[4, 2, 1])
        r = c.run()
        for key in ("heat_capacity", "entropy", "log_partition"):
            assert getattr(r, key)().coefficients == pytest.approx(
                getattr(plain, key)().coefficients, abs=1e-13)
        assert r.cumulant("one", 4).coefficients[0] == pytest.approx(-1/16)
        if not reuse:
            first = r
            info = r["thermal_cumulants"]
            assert info["graph_count"] == info["site_clusters"]
        for name in probes:
            for k in (1, 2, 4):
                assert r.cumulant(name, k).coefficients == pytest.approx(
                    first.cumulant(name, k).coefficients, abs=1e-12)
    equal = glc.high_temperature(m, order=4)
    equal.add_cumulants({"both": probes["both"]}, orders=[1, 2, 4])
    merged = equal.run()
    info = merged["thermal_cumulants"]
    assert info["graph_count"] < info["site_clusters"]
    for k in (1, 2, 4):
        assert merged.cumulant("both", k).coefficients == pytest.approx(
            first.cumulant("both", k).coefficients, abs=1e-12)


def test_shifted_probe_identity_and_first_order_only():
    m = glc.model(field=FIELD)
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], J)
    shifted = glc.onsite([[[1000000.5, 0], [0, 999999.5]]])
    c = glc.high_temperature(m, order=4)
    c.add_cumulants({"z": glc.spin("z"), "offset": shifted}, orders=[1, 2, 3, 6])
    r = c.run()
    for k in (1, 2, 3, 6):
        expected = list(r.cumulant("z", k).coefficients)
        if k == 1:
            expected[0] += 1000000
        assert r.cumulant("offset", k).coefficients == pytest.approx(expected, abs=1e-12)
    first = glc.high_temperature(m, order=4)
    first.add_cumulants({"z": glc.spin("z")}, orders=[1])
    assert first.run().cumulant("z", 1).coefficients == pytest.approx(
        r.cumulant("z", 1).coefficients, abs=1e-12)


def test_all_spanning_trees_in_asymmetric_tetrahedron():
    np = pytest.importorskip("numpy")
    m = glc.model(field=FIELD)
    sites = [m.add_spin(.5, [i/4]) for i in range(4)]
    spin = [np.kron(np.eye(2**i), np.kron(spins(.5), np.eye(2**(3-i)))) for i in range(4)]
    h = -sum(t * op for s in spin for t, op in zip(FIELD, s))
    for i in range(4):
        for j in range(i):
            exchange = np.roll(np.array(J), i+j, axis=0) / (i-j)
            m.add_exchange(sites[i], sites[j], [0], exchange.tolist())
            h += sum(exchange[k, l]*spin[i][k] @ spin[j][l]
                     for k in range(3) for l in range(3))
    weights = [.8, .3, -.4, -.2]
    q = sum(w*s[1] for w, s in zip(weights, spin))
    ref = independent(h, q, 3, 6)
    calc = glc.high_temperature(m, order=3, limits={"max_states": 8})
    calc.add_cumulants({"s": glc.spin("y", weights=weights)}, orders=[2, 4, 5, 6])
    r = calc.run()
    # Four stars and twelve paths. The distinct vertex labels preclude reuse.
    assert r["thermal_cumulants"]["tree_classes"] == 16
    for k in (2, 4, 5, 6):
        assert r.cumulant("s", k, per="cell").coefficients == pytest.approx(ref[:, k], abs=2e-12)
    request = calc.request()
    request["limits"]["selection_rules"] = False
    with pytest.raises((ValueError, RuntimeError), match="(limit|states|basis)"):
        glc.run(request)


@pytest.mark.parametrize("backend", ["rational", "local"])
def test_unsupported_backends(backend):
    options = {"arithmetic": "rational"} if backend == "rational" else {"backend": "local"}
    with pytest.raises(ValueError):
        calc = glc.high_temperature(single(), order=4, **options)
        calc.add_cumulants({"m": glc.spin("x")}, orders=[2])


def test_no_silent_native_fallback():
    calc = glc.high_temperature(single(), order=3)
    calc.add_cumulants({"s": glc.spin("x")}, orders=[2])
    for change in [{"field_order": 3}, {"kind": "high_field"}, {"arithmetic": "rational"}]:
        req = calc.request()
        req["expansion"].update(change)
        with pytest.raises(ValueError):
            glc.run(req)
