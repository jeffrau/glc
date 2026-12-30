"""Independent equal-time classical checks, including the last two powers."""
from copy import deepcopy
from itertools import product
import cmath
import json
import math
import os
import subprocess

import pytest
import glc

X, Y, Z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
x, y, z = glc.spin_components()
TAU = 2*math.pi


def check(a, b, tol=2e-13):
    assert tuple(a) == pytest.approx(tuple(b), abs=tol, rel=tol)


def times(a, b):
    return [sum(a[k]*b[n-k] for k in range(n+1)) for n in range(len(a))]


def total(values):
    return math.fsum(z.real for z in values) + 1j*math.fsum(z.imag for z in values)


def covariance(samples, p, divide):
    """Each sample gives weight, energy, Q_A(q), Q_B(q) for the entire system."""
    def mean(select):
        return [total([w*select(a, b)*(-h)**n for w, h, a, b in samples])/math.factorial(n)
                for n in range(p+1)]
    norm = mean(lambda a, b: 1)

    def normalize(numerator):
        c = []
        for n, value in enumerate(numerator):
            c.append((value-sum(c[k]*norm[n-k] for k in range(n)))/norm[0])
        return c

    a, b = (normalize(mean(f)) for f in (lambda a, b: a.conjugate(), lambda a, b: b))
    pair = normalize(mean(lambda a, b: a.conjugate()*b))
    return [(v-u)/divide for u, v in zip(times(a, b), pair)]


def chain(spec, field=None, exchange=-1):
    m = glc.model(field=field)
    a = m.add_spin(spec)
    return m, a, m.add_exchange(a, a, [1], exchange)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6])
def test_infinite_chain_analytic_series(n):
    # For an O(n) chain <s_i.s_j> = u(beta)^|i-j|, where u is the
    # logarithmic derivative of the single-bond partition function.
    d = max(3, n)
    m, a, link = chain(glc.classical_spin(n))
    direction = Z if n == 1 else [1]+[0]*(d-1)
    p = 5 if n <= 3 else 3
    calc = glc.high_temperature(m, order=p)
    calc.add_static_structure_factor({"s": glc.spin(direction)}, momenta=[[0], [.5]])
    r = calc.run()
    u = [0, 1/n, 0, -1/(n*n*(n+2)), 0, 2/(n**3*(n+2)*(n+4))][:p+1]
    corr = [[1/n]+[0]*p]
    for distance in range(p):
        corr.append(times(corr[-1], u))
    for distance, values in enumerate(corr):
        check(r.physical_correlation("s", a, a, [distance]), values)
        check(r.correlation("s", "s", [-distance]), values)
    check(r.correlation("s", "s", [p+1]), [0]*(p+1))
    for q in (0, .5, .17, 1.13):
        fourier = [row[0]+2*sum(v*math.cos(TAU*q*j) for j, v in enumerate(row) if j)
                   for row in zip(*corr)]
        check(r.variance("s", momentum=[q]).coefficients, fourier)
    assert r.series("static_structure_q0_probe0").order == p
    assert len(r.connected_correlations("s", "s")) == 2*p+1


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("q", [0, 1/8, 3/8])
def test_periodic_signs_direct_fourier(reverse, q):
    # With four physical links plus two possible bond insertions there is no
    # winding graph on eight sites. Include a nonzero mean and a bond midpoint.
    m, a, link = chain(glc.classical_ising(), field=[0, 0, .375], exchange=-.75)
    c = glc.high_temperature(m, order=4)
    b = link.bond.reversed() if reverse else link.bond
    c.add_observable({"s": glc.spin(Z), "b": glc.bond_operator([b], 1),
                      "p": glc.onsite([z/2+3*z**2])})
    c.add_covariances(momenta=[[q]], pairs=[dict(a=0, b=1, delta=[-1])])
    r = c.run()
    assert r["static_structure"]["components"][1]["position"] == [.5, 0, 0]
    samples = []
    for s in product((-1, 1), repeat=8):
        bonds = [v*s[(i+1) % 8] for i, v in enumerate(s)]
        h = -.75*sum(bonds)-.375*sum(s)
        def amplitude(v, center):
            return sum(t*cmath.exp(1j*TAU*q*(i+center)) for i, t in enumerate(v))
        samples.append((h, dict(s=amplitude(s, 0), b=amplitude(bonds, .5),
                                p=amplitude([v/2+3 for v in s], 0))))
    for u, v in product(r.observable_names, repeat=2):
        expected = covariance([(1, h, data[u], data[v]) for h, data in samples], 4, 8)
        check(r.covariance(u, v, momentum=[q]).coefficients, expected)
        check(r.covariance({u: 1}, {v: 1}, momentum=[q]).coefficients, expected)
        check(r.susceptibility(u, v).coefficients[1:], r.covariance(u, v).coefficients[:-2])
    check(r.correlation(0, 1, [-1]), r.correlation("s", "b", [-1]))
    check(r.correlation("s", "b", [0]), r.correlation("s", "b", [-1]))


def sphere_grid():
    # Four-point Gauss-Legendre in z and nine equally spaced azimuths
    # integrate all polynomials of degree <= 7 on the sphere.
    for branch, sign in product((-1, 1), repeat=2):
        z0 = sign*math.sqrt((3+branch*2*math.sqrt(6/5))/7)
        w = (18-branch*math.sqrt(30))/36
        r = math.sqrt(1-z0*z0)
        for j in range(9):
            yield w, (r*math.cos(TAU*j/9), r*math.sin(TAU*j/9), z0)


def triangle(**limits):
    m = glc.model(field=[.25, -.5, .75], mu_b=.5)
    a = m.add_spin(glc.classical_ising(axis=[3, 4, 0]), [0], onsite=x**3/3)
    b = m.add_spin(glc.classical_planar(), [.25], onsite=x*y/2)
    c = m.add_spin(glc.classical_heisenberg(), [.75], g=[[1, .5, 0], [0, 2, 0], [0, 0, 1]])
    m.add_exchange(a, b, [0], -1)
    m.add_exchange(b, c, [0], [[0, 1, 0], [0, 0, -.5], [0, 0, 0]])
    ca = m.add_exchange(c, a, [0], [[0, 0, 0], [0, 0, 0], [1, 0, 0]])
    calc = glc.high_temperature(m, order=4, limits=limits)
    # The bond is stored c->a. Its reversed physical probe is x_a y_c.
    calc.add_static_structure_factor({
        "M": glc.moment(X), "Q": glc.onsite([x, y**2, z]),
        "B": glc.bond_operator([ca.bond.reversed()], [[0, 1, 0], [0]*3, [0]*3])},
        momenta=[[.31], [0]])
    return calc


def test_mixed_triangle_all_channels_against_direct_integration():
    # Per site, degree <=12 in the planar angle and <=6 on the sphere
    # after including both operator insertions through fourth order.
    r = triangle().run()
    for q in (0., .31):
        samples = []
        phase = lambda pos: cmath.exp(1j*TAU*q*pos)
        for s, j, (w, (u, v, t)) in product((-1, 1), range(13), sphere_grid()):
            a, b = .6*s, .8*s
            c, d = math.cos(TAU*j/13), math.sin(TAU*j/13)
            h = a**3/3+c*d/2-a*c-b*d+c*v-.5*d*t+t*a
            h -= .5*(.25*(a+c+u+.5*v)-.5*(b+d+2*v)+.75*t)
            samples.append((w, h, dict(
                M=.5*(a+phase(.25)*c+phase(.75)*(u+.5*v)),
                Q=a+phase(.25)*d*d+phase(.75)*t, B=phase(.375)*a*v)))
        for i, j in product(("M", "Q", "B"), repeat=2):
            expected = covariance([(w, h, data[i], data[j]) for w, h, data in samples], 4, 3)
            check(r.covariance(i, j, momentum=[q]).coefficients, expected)
            check(r.covariance(i, j, momentum=[-q]).coefficients, [v.conjugate() for v in expected])
            check(r.covariance(i, j, momentum=[q], per="cell").coefficients, [3*v for v in expected])
    assert abs(r.covariance("M", "B", momentum=[.31]).coefficients[1].imag) > 1e-4


@pytest.mark.parametrize("opts", [
    {"classical_reference": True}, {"thermal_graphs": False}, {"selection_rules": False},
    {"classical_reference": True, "selection_rules": False, "kernel_cache_bytes": 0}])
def test_optimized_vs_unpruned_and_full_powers(opts):
    a = triangle().run()
    b = triangle(**opts).run()
    for i, j in product(range(7), repeat=2):
        for connected in (False, True):
            check(a.correlation(i, j, connected=connected), b.correlation(i, j, connected=connected))
    for u, v in product(("M", "Q", "B"), repeat=2):
        check(a.covariance(u, v, momentum=[.123]).coefficients,
              b.covariance(u, v, momentum=[.123]).coefficients)


@pytest.mark.parametrize("n,p", [(1, 6), (2, 4), (3, 4)])
def test_square_final_two_powers_and_hermiticity(n, p):
    cell = glc.unit_cell([1, 0], [0, 1])
    cell.add_site([0, 0])
    m = glc.model(cell, spin=glc.classical_spin(n))
    m.add_exchange(glc.neighbours(cell), -1)
    op = glc.spin(Z if n == 1 else X)
    calc = glc.high_temperature(m, order=p)
    calc.add_static_structure_factor({"s": op}, momenta=[[0, 0], [.5, .5]])
    r = calc.run(threads=1)
    assert r["static_calculation"]["graph_hits"] > 0
    assert r["static_calculation"]["classical"]["forbidden_weight_relative_residual"] < 2e-13
    if glc.has_openmp:
        parallel = calc.run(threads=3)
        assert r["static_structure"] == parallel["static_structure"]
    # Bipartite sign reversal changes K to -K, including the last powers.
    zero = r.variance("s").coefficients
    check(r.variance("s", momentum=[.5, .5]).coefficients, [v*(-1)**i for i, v in enumerate(zero)])
    long = glc.high_temperature(m, order=p+2, arithmetic="rational" if glc.has_exact else "floating")
    long.add_observable("s", op)
    check(zero, [float(v) for v in long.run().susceptibility("s").coefficients[1:]])
    assert zero[-1] and zero[-2]
    if n == 1:
        # sigma = 2 Sz. No classical graph or moment kernel on this side.
        quantum = glc.model(cell, spin=.5)
        quantum.add_exchange(glc.neighbours(cell), [[0]*3, [0]*3, [0, 0, -4]])
        c = glc.high_temperature(quantum, order=4)
        c.add_static_structure_factor({"s": glc.spin([0, 0, 2])})
        q = c.run()
        for momentum in ([0], [.32, -.17], [.5, .5]):
            check(q.variance("s", momentum=momentum).coefficients,
                  r.variance("s", momentum=momentum).coefficients[:5])


@pytest.mark.parametrize("n", [1, 2, 3])
def test_anisotropy_and_field_mixed_parity(n):
    s = z if n == 1 else x
    m = glc.model(field=[.25, .125, -.375])
    a = m.add_spin(glc.classical_spin(n), onsite=s/5 + s**2/3 + s**3/7)
    link = m.add_exchange(a, a, [1], -.75)
    probes = {"A": glc.onsite([s+s**2]), "B": glc.bond_energy(link), "C": glc.onsite([2*s**2])}

    def run(p, **limits):
        calc = glc.high_temperature(m, order=p, limits=limits)
        calc.add_observable(probes)
        calc.add_covariances()
        return calc.run()

    fast = run(3)
    full = run(3, classical_reference=True, selection_rules=False, thermal_graphs=False)
    longer = run(4)
    for u, v in product(probes, repeat=2):
        check(fast.susceptibility(u, v).coefficients[1:], fast.covariance(u, v).coefficients[:2])
        for d in range(-4, 5):
            ref = fast.correlation(u, v, [d])
            check(ref, full.correlation(u, v, [d]))
            check(ref, longer.correlation(v, u, [-d])[:4])


@pytest.mark.parametrize("reference", [False, True])
def test_bond_probe_connects_independent_subsystems(reference):
    # No H bond survives. Adjacent measurements share a fluctuating sign.
    # For t=tanh(beta), <B0 B1>_c=t^2-t^4 and <B0 B0>_c=1-t^4.
    m, a, link = chain(glc.classical_ising(), field=Z, exchange=0)
    c = glc.high_temperature(m, order=4, limits={"classical_reference": reference})
    c.add_static_structure_factor({"B": glc.bond_operator([link.bond], 1),
                                   "s": glc.spin(Z), "h": glc.bond_energy(link)})
    r = c.run()
    check(r.connected_correlation("B", "B"), [1, 0, 0, 0, -1])
    check(r.connected_correlation("B", "B", [1]), [0, 0, 1, 0, -5/3])
    check(r.correlation("B", "B", [3]), [0, 0, 0, 0, 1])
    check(r.connected_correlation("B", "B", [3]), [0]*5)
    check(r.connected_correlation("s", "B", [-1]), [0, 1, 0, -4/3, 0])
    check(r.connected_correlation("s", "B", [1]), [0]*5)
    check(r.variance("h").coefficients, [0]*5)


@pytest.mark.parametrize("sign", [-1, 1])
def test_reversed_cell_crossing_with_rectangular_projection(sign):
    m = glc.model()
    a = m.add_spin(glc.classical_planar(), [.125], field=X)
    b = m.add_spin(glc.classical_ising(axis=Z), [.75], field=Z)
    link = m.add_exchange(b, a, [sign], 1)
    c = glc.high_temperature(m, order=3)
    # The scalar exchange projects to zero, while z_b x_a remains.
    c.add_static_structure_factor({"Q": glc.bond_operator(link.bond.reversed(),
                                                        [[0, 0, 1], [0]*3, [0]*3]),
                                   "x": glc.spin(X), "z": glc.spin(Z)}, momenta=[[.26]])
    r = c.run()
    center = (.75+sign+.125)/2
    assert r["static_structure"]["components"][0]["position"] == [center, 0, 0]
    check(r.connected_correlation("Q", "x", [sign]), [0, .5, 0, -17/48])
    check(r.connected_correlation("Q", "x", [0]), [0]*4)
    check(r.connected_correlation("Q", "z", [0]), [0, .5, 0, -9/16])
    for q in (.26, -.37):
        phase = cmath.exp(1j*TAU*q*(sign+.125-center))
        check(r.covariance("Q", "x", momentum=[q]).coefficients,
              [0, phase/4, 0, -17*phase/96])


def test_lazy_eager_and_archived_real_space(tmp_path, monkeypatch):
    m, a, link = chain(glc.classical_ising(), field=[0, 0, .5])
    c = glc.high_temperature(m, order=4, field_order=4)
    c.add_observable("s", glc.spin(Z))
    live = c.run()
    assert "static_structure" not in live
    dest = tmp_path/"saved.json"
    live.save(dest)
    with pytest.raises(ValueError, match="saved"):
        glc.Result.load(dest).variance("s")
    with pytest.raises(KeyError):
        live.variance("wrong")
    assert "static_structure" not in live
    before = live["series"].copy()
    assert live["algorithm"] == "renormalized"
    live.variance("s", momentum=[.25])
    assert live["algorithm"] == "renormalized"
    assert live["static_calculation"]["classical"]["kernel"] == "scalar_ising"
    forced = glc.high_temperature(m, order=4, algorithm="renormalized")
    forced.add_observable("s", glc.spin(Z))
    result = forced.run()
    with pytest.raises(ValueError, match="static_structure"):
        result.variance("s")
    assert "static_structure" not in result["input"]
    assert all(live["series"][k] == v for k, v in before.items())
    c.add_covariances(momenta=[[.25]], pairs=[dict(a=0, b=0, delta=[2])])
    eager = c.run()
    assert eager["algorithm"] == "clusters"
    direct = glc.run(c.request())
    native = glc.native_input(c.request())
    config = tmp_path/"model.json"
    config.write_text(json.dumps(native))
    if os.environ.get("GLC_TEST_BINARY"):
        raw = json.loads(subprocess.check_output([os.environ["GLC_TEST_BINARY"], "run", config]))
        assert raw["static_structure"] == eager["static_structure"]
    live.save(dest)
    monkeypatch.setattr(glc._native, "thermal_covariance_json", lambda *_: pytest.fail("rerun"))
    for r in (live, eager, direct, glc.Result.load(dest), glc.run(config)):
        check(r.physical_correlation("s", 0, 0, [2]), eager.correlation(0, 0, [2]))
        check(r.variance("s", momentum=[.34]).coefficients, live.variance("s", momentum=[.34]).coefficients)
        assert r.variance("s").variable == "beta"
    check(live.physical_correlation("s", a, a, [2]), eager.correlation(0, 0, [2]))


def test_constant_zero_and_tiny_components():
    m = glc.model(field=[0, 0, 1e-18])
    m.add_spin(glc.classical_ising())
    c = glc.high_temperature(m, order=4)
    c.add_static_structure_factor({"zero": glc.spin(X), "K": glc.onsite([1000*z**2])}, momenta=[])
    r = c.run()
    assert r["static_structure"]["channels"] == ["zero", "K"]
    assert r["static_calculation"]["finite_solves"] == 0
    check(r.correlation("K", "K"), [1e6]+[0]*4)
    check(r.variance("K").coefficients, [0]*5)
    check(r.variance("zero").coefficients, [0]*5)
    c = glc.high_temperature(m, order=3)
    c.add_static_structure_factor({"z": glc.spin(Z), "Q": glc.onsite([10**12*z**2 + z/8])})
    r = c.run()
    check(r.covariance("Q", "z").coefficients, [.125, 0, 0, 0])
    assert r.variance("z").coefficients[2] == pytest.approx(-1e-36, rel=1e-14, abs=0)


def test_recombination_neutron_and_length():
    m, a, link = chain(glc.classical_heisenberg())
    m.set_g(a, [[1, 0, 0], [1, 2, 0], [0, 0, 3]])
    c = glc.high_temperature(m, order=4)
    c.add_static_structure_factor({**glc.cartesian_moments(), **glc.cartesian_spins()})
    r = c.run()
    s = r.variance("Sx", momentum=[.25]).coefficients
    check(r.neutron_intensity([.25]).coefficients, [14*v for v in s])
    check(r.neutron_intensity([.25], components=("Sx", "Sy", "Sz")).coefficients, [2*v for v in s])
    check(r.variance({"Sx": 1j, "Sy": 2}, momentum=[.25]).coefficients, [5*v for v in s])
    check(r.correlation_length_squared("Sx").coefficients, [0, 1/3, 2/9, 4/45, 8/405])


@pytest.mark.parametrize("key", ["max_clusters", "max_local_workspace_bytes", "max_support_workspace_bytes"])
def test_static_limits(key):
    c = triangle(**{key: 1})
    with pytest.raises((ValueError, RuntimeError)):
        c.run()


@pytest.mark.parametrize("update", [
    {"probes": []}, {"probes": [{"kind": "nonsense", "name": "x"}]},
    {"pairs": [{"a": 1000, "b": 0, "delta": [0]}]},
    {"pairs": [{"a": 0, "b": 0, "delta": [0, 1]}]}, {"momenta": [[1, 0, 0, 0]]},
    {"unsupported": True}])
def test_invalid_static_requests(update):
    request = deepcopy(triangle().request())
    request["static_structure"].update(update)
    with pytest.raises((ValueError, RuntimeError)):
        glc.run(request)


def test_reject_duplicate_names_rational_and_dynamics():
    c = triangle()
    request = c.request()
    request["static_structure"]["probes"][1]["name"] = "M"
    with pytest.raises(ValueError, match="unique"):
        glc.run(request)
    m, _, _ = chain(glc.classical_ising())
    c = glc.high_temperature(m, order=3, arithmetic="rational")
    with pytest.raises(ValueError):
        c.add_static_structure_factor({"s": glc.spin(Z)})
    with pytest.raises(ValueError):
        c.add_covariances()
    with pytest.raises(ValueError):
        glc.high_temperature(m, order=2).add_dynamical_structure_factor({"s": glc.spin(Z)})
