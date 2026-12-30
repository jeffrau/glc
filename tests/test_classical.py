"""Classical high temperature. Independent sign sums, cubature and exact controls."""
from decimal import Decimal
from fractions import Fraction as F
from itertools import product
import json
import math
import os
import random
import subprocess

import pytest
import glc

x, y, z = glc.spin_components()
X, Y, Z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
arithmetic = ["floating"] + (["rational"] if glc.has_exact else [])
exact = pytest.mark.skipif(not glc.has_exact, reason="needs GMP")


def coefficients(series):
    return series.coefficients


def check(series, expected, tol=2e-13):
    if isinstance(series, glc.ExactSeries):
        assert coefficients(series) == tuple(expected)
    else:
        assert coefficients(series) == pytest.approx([float(x) for x in expected], abs=tol, rel=tol)


def same(left, right, tol=2e-13):
    assert set(left.series_names) == set(right.series_names)
    for name in left.series_names:
        a, b = left.series(name), right.series(name)
        assert a.variable == b.variable and a.order == b.order
        if isinstance(a, glc.ExactSeries):
            assert a.log_offset == b.log_offset
        check(a, b.coefficients, tol)


def isolated(spec, onsite=None, **kwargs):
    m = glc.model(**kwargs)
    m.add_spin(spec, onsite=onsite)
    return m


@pytest.mark.parametrize("mode", arithmetic)
def test_public_schema_and_saved_requests(mode):
    constructors = ["classical_spin", "classical_ising", "classical_planar", "classical_heisenberg",
                    "as_classical", "as_classical_ising", "as_classical_planar", "as_classical_heisenberg"]
    assert set(constructors) <= set(glc.__all__)
    calc = glc.high_temperature(square(2), order=4, arithmetic=mode)
    calc.add_observable("x", glc.spin(X))
    request = calc.request()
    assert request["model"]["classical_schema"] == "v1"
    current = calc.run(threads=1)
    assert current["classical"]["schema"] == "v1"
    request["model"]["classical_schema"] = "experimental_v1"
    same(glc.run(request, threads=1), current)


def square(n, j=-1):
    cell = glc.unit_cell([1, 0], [0, 1])
    cell.add_site([0, 0])
    m = glc.model(cell, spin=glc.classical_spin(n))
    m.add_exchange(glc.neighbours(cell), j)
    return m


@pytest.mark.parametrize("mode", arithmetic)
@pytest.mark.parametrize("n,p,log_z,reduced", [
    (1, 8, [0, 0, 1, 0, F(5, 6), 0, F(32, 45), 0, F(425, 252)],
     [1, 4, 12, F(104, 3), 92, F(3608, 15), F(3056, 5)]),
    (2, 5, [0, 0, F(1, 2), 0, F(3, 32), 0], [1, 2, 3, F(17, 4)]),
    (3, 5, [0, 0, F(1, 3), 0, F(7, 270), 0], [1, F(4, 3), F(4, 3), F(56, 45)])])
def test_square_controls(mode, n, p, log_z, reduced):
    calc = glc.high_temperature(square(n), algorithm="clusters", order=p, arithmetic=mode)
    calc.add_observable("m", glc.spin(Z if n == 1 else X))
    r = calc.run(threads=1)
    log_z = list(log_z)
    if mode == "floating":
        log_z[0] = math.log(2) if n == 1 else 0
    else:
        assert r.log_partition().log_offset == (2 if n == 1 else 1, 1)
    check(r.log_partition(), log_z)
    check(r.susceptibility("m"), [0]+[F(q, n) for q in reduced])
    check(r.expectation("m"), [0]*p)
    check(r.energy, [-i*c for i, c in enumerate(log_z) if i])
    check(r.heat_capacity(), [i*(i-1)*c for i, c in enumerate(log_z)])
    check(r.entropy(), [(1-i)*c for i, c in enumerate(log_z)])
    assert r["classical"]["cache_hits"] > 0
    assert r["classical"]["kernel"] == {1: "scalar_ising", 2: "xy_currents", 3: "sphere_moments"}[n]


@pytest.mark.parametrize("mode", arithmetic)
@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 11])
def test_sphere_moments_and_derivatives(mode, n):
    d = max(3, n)
    s = glc.spin_components(d)
    axis = Z if n == 1 else [1]+[0]*(d-1)
    m = isolated(glc.classical_spin(n))
    c = glc.high_temperature(m, order=6, field_order=6, arithmetic=mode)
    c.add_observable("m", glc.spin(axis))
    r = c.run()
    check(r.susceptibility("m"), [0, F(1, n), 0, 0, 0, 0])
    mu2, mu4, mu6 = F(1, n), F(3, n*(n+2)), F(15, n*(n+2)*(n+4))
    for i, kappa in enumerate([0, mu2, 0, mu4-3*mu2**2, 0, mu6-15*mu4*mu2+30*mu2**3], 1):
        check(r.field_derivative("m", i), [0]*i+[kappa]+[0]*(6-i))
    if n > 1:
        c = glc.high_temperature(m, order=3, arithmetic=mode)
        c.add_observable("q", glc.onsite([s[0]**2*s[1]**2]))
        check(c.run().expectation("q"), [F(1, n*(n+2)), 0, 0])


@pytest.mark.parametrize("mode", arithmetic)
def test_sixfold_planar_and_uniaxial_potentials(mode):
    harmonic = x**6 - 15*x**4*y**2 + 15*x**2*y**4 - y**6
    m = isolated(glc.classical_planar(), onsite=harmonic)
    c = glc.high_temperature(m, order=6, arithmetic=mode)
    c.add_observable("q", glc.onsite([harmonic]))
    r = c.run()
    check(r.log_partition(), [0, 0, F(1, 4), 0, F(-1, 64), 0, F(1, 576)])
    check(r.expectation("q"), r.energy.coefficients)
    m = isolated(glc.classical_heisenberg(), onsite=z**6)
    r = glc.high_temperature(m, order=2, arithmetic=mode).run()
    check(r.log_partition(), [0, -F(1, 7), (F(1, 13)-F(1, 49))/2])


@pytest.mark.parametrize("mode", arithmetic)
def test_odd_ising_anisotropy_and_projection(mode):
    m = isolated(glc.classical_ising(axis=[3, 4, 0]), onsite=3*(x*x+y*y)**2 + 2*x,
                 field=[2, 0, 0])
    c = glc.high_temperature(m, algorithm="clusters", order=6, arithmetic=mode, field_order=4)
    c.add_observable("M", glc.spin([3, 4, 0]))
    r = c.run()
    assert r["classical"]["kernel"] == "scalar_ising"
    check(r.energy, [3, 0, 0, 0, 0, 0])
    check(r.expectation("M"), [0]*6)
    check(r.field_derivative("M", 4), [0, 0, 0, 0, -1250, 0, 0])
    m.set_field(m.cell.sites[0], [0, 0, 0])
    r = glc.high_temperature(m, order=4, arithmetic=mode).run()
    check(r.energy, [3, -F(36, 25), 0, F(6, 5)**4/3])


def test_tiny_field_survives_and_zero_source_remains_named():
    m = isolated(glc.classical_ising(), field=[0, 0, 1e-20])
    c = glc.high_temperature(m, order=4)
    c.add_observable({"z": glc.spin(Z), "x": glc.spin(X), "c": glc.onsite([7*z**2])})
    r = c.run()
    assert r.expectation("z").coefficients[1] == pytest.approx(1e-20, abs=1e-35)
    assert r.observable_names == ("z", "x", "c")
    check(r.expectation("x"), [0]*4)
    check(r.expectation("c"), [7, 0, 0, 0])
    for a in r.observable_names:
        for b in ("c", "x"):
            check(r.susceptibility(a, b), [0]*4)


@pytest.mark.parametrize("n1,n2", [(1, 1), (1, 2), (2, 3), (3, 1), (4, 6)])
@pytest.mark.parametrize("mode", arithmetic)
def test_rectangular_exchange(mode, n1, n2):
    d = max(n1, n2, 3)
    j = [[(i+1)*3-k for k in range(d)] for i in range(d)]
    e = [[int(i == k) for k in range(d)] for i in range(d)]
    m = glc.model()
    a, b = [m.add_site(glc.classical_spin(n, embedding=[row[:n] for row in e])) for n in (n1, n2)]
    term = m.add_exchange(b, a, [0], tuple(zip(*j)))
    def response(probe):
        c = glc.high_temperature(m, order=3, arithmetic=mode)
        c.add_observable("b", probe)
        return c.run()
    r = response(glc.bond_energy(term))
    same(r, response(glc.bond_operator(term.bond.reversed(), j)))
    scale = F(sum(v*v for row in j[:n1] for v in row[:n2]), n1*n2)
    check(r.energy_per_cell, [0, -scale, 0])
    check(r.expectation("b"), [0, -scale/2, 0])
    check(r.susceptibility("b"), [0, scale/2, 0])
    assert len(r["classical"]["links"][0]["J"]) == n1
    assert len(r["classical"]["links"][0]["J"][0]) == n2


@pytest.mark.parametrize("mode", arithmetic)
def test_source_only_link_and_mixed_normalization(mode):
    m = glc.model()
    a, b = m.add_spin(glc.classical_ising()), m.add_spin(glc.classical_planar())
    term = m.add_exchange(a, b, [0], 1)
    c = glc.high_temperature(m, order=4, arithmetic=mode)
    c.add_observable("bond", glc.bond_operator(term.bond, [[0, 0, 0], [0, 0, 0], [1, 0, 0]]))
    r = c.run()
    check(r.energy, [0]*4)
    check(r.susceptibility("bond"), [0, F(1, 4), 0, 0])
    if mode == "rational":
        assert r.entropy().log_offset == (2, F(1, 2))
        assert r.log_partition(per="cell").log_offset == (2, 1)
    else:
        assert r.entropy().coefficients[0] == pytest.approx(math.log(2)/2)


def mean_series(states, k, p):
    # Blind finite-sample average. states consists of (energy, A, B, ...).
    return [sum(row[k]*(-row[0])**i for row in states)/(len(states)*math.factorial(i))
            for i in range(p+1)]


def divided(numer, denom):
    out = []
    for i, c in enumerate(numer):
        out.append((c-sum(v*denom[i-j] for j, v in enumerate(out)))/denom[0])
    return out


def compare_finite(r, states, sites, names, tol=2e-13):
    # Direct sums use no supports, logarithms, derivatives or sphere-moment
    # formulas. Divide once by the complete finite partition function.
    p = r.order-1
    rows = [tuple(row)+(1,) for row in states]
    denom = mean_series(rows, -1, p)
    check(r.energy, [v/sites for v in divided(mean_series(rows, 0, p), denom)], tol)
    means = [divided(mean_series(rows, j+1, p), denom) for j in range(len(names))]
    for i, a in enumerate(names):
        check(r.expectation(a), [v/sites for v in means[i]], tol)
        for j, b in enumerate(names):
            ab = [(row[0], row[i+1]*row[j+1]) for row in rows]
            products = divided(mean_series(ab, 1, p-1), denom)
            connected = [v-sum(means[i][k]*means[j][n-k] for k in range(n+1))
                         for n, v in enumerate(products)]
            check(r.susceptibility(a, b), [0]+[v/sites for v in connected], tol)


@pytest.mark.parametrize("seed", range(6))
def test_periodic_sign_chain_against_full_finite_sum(seed):
    rng = random.Random(seed)
    h, g, j, k, odd = [F(rng.choice([-4, -2, 1, 3]), 8) for _ in range(5)]
    # An eight-spin ring cannot wind in the first six orders.
    m = glc.model(field=[h, 0, 0], mu_b=2)
    a = m.add_spin(glc.classical_ising(axis=X), onsite=F(1, 5)*x*x + odd*x**3)
    b = m.add_spin(glc.classical_ising(axis=Y), field=[0, g, 0])
    links = [m.add_exchange(a, b, [0], [[0, j, 0], [2, 0, 0], [0, 0, 0]]),
             m.add_exchange(b, a, [1], [[0, 3, 0], [k, 0, 0], [0, 0, 0]])]
    calc = glc.high_temperature(m, algorithm="clusters", order=6)
    calc.add_observable({"M": glc.moment([1, -1, 0]), "B": glc.bond_energy(links),
                         "onsite": glc.onsite([x*x, y])})
    r = calc.run(threads=1)
    assert r["classical"]["kernel"] == "scalar_ising"
    states = []
    for s in product((-1, 1), repeat=8):
        sa, sb = sum(s[::2]), sum(s[1::2])
        bond = sum((j if i % 2 == 0 else k)*v*s[(i+1)%8] for i, v in enumerate(s))
        states.append((bond + (odd-2*h)*sa-2*g*sb+F(4, 5), 2*(sa-sb), bond, 4+sb))
    compare_finite(r, states, 8, r.observable_names)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def apply(matrix, v):
    return [dot(row, v) for row in matrix]


def circle(n):
    return [(math.cos(2*math.pi*i/n), math.sin(2*math.pi*i/n), 0) for i in range(n)]


def icosahedron():
    t = (1+math.sqrt(5))/2
    for a, b in product((-1, 1), repeat=2):
        v = [0, a/math.sqrt(1+t*t), b*t/math.sqrt(1+t*t)]
        for i in range(3):
            yield v[i:] + v[:i]


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_triangle_against_direct_cubature(reverse):
    # Degree eight per circle (four quadratic factors), four on the sphere.
    # The nine-point circle and icosahedron integrate those degrees exactly.
    m = glc.model(mu_b=.5, field=[1, -.7, .3])
    g = [[2, -.5, 0], [.1, 1, .3], [.4, 0, 1]]
    a = m.add_spin(glc.classical_ising(axis=[1, 1, 1]), g=g, onsite=(x-y+z)**3/7)
    b = m.add_spin(glc.classical_planar(), field=[.25, -.5, .5], onsite=x*y/5)
    c = m.add_spin(glc.classical_heisenberg(), onsite=(2*z-y)/7)
    j = [[.8, -.25, 0], [0, .6, -.1], [-.2, .5, .3]]
    k = [[0, 1, 0], [-1, .3, 0], [0, 0, 0]]
    t = [[1, 0, -.2], [0, 0, .1], [.7, 0, 0]]
    def bond(u, v, matrix):
        if reverse:
            return m.add_exchange(v, u, [0], tuple(zip(*matrix))).bond.reversed()
        return m.add_exchange(u, v, [0], matrix).bond
    ab, bc = bond(a, b, j), bond(b, c, k)
    bond(c, a, t)
    calc = glc.high_temperature(m, order=4)
    calc.add_observable({"M": glc.moment([1, 0, -.5], weights=[1, -.5, 2]),
                         "B": glc.bond_operator([ab, bc], tensors=[t, j]),
                         "A": glc.onsite([x*y, y**2, z])})
    r = calc.run(threads=1)
    states = []
    for s, v, w in product((-1, 1), circle(9), icosahedron()):
        u = [s/math.sqrt(3)]*3
        zeeman = -.5*(dot([1, -.7, .3], apply(g, u)) + dot([.25, -.5, .5], v)
                       + dot([1, -.7, .3], w))
        onsite = u[0]**3/7 + v[0]*v[1]/5 + (2*w[2]-w[1])/7
        h = dot(u, apply(j, v)) + dot(v, apply(k, w)) + dot(w, apply(t, u))
        moment = .5*dot([1, 0, -.5], [i-.5*l+2*m for i, l, m in zip(apply(g, u), v, w)])
        states.append((h+zeeman+onsite, moment, dot(u, apply(t, v))+dot(v, apply(j, w)),
                       u[0]*u[1]+v[1]**2+w[2]))
    compare_finite(r, states, 3, r.observable_names)


@pytest.mark.parametrize("mode", arithmetic)
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
def test_direct_power_reference(mode, kind):
    n = max(3, kind)
    m = glc.model()
    axes = glc.spin_components(n)
    s = axes[-1] if kind == 1 else axes[0]
    a = m.add_spin(glc.classical_spin(kind), onsite=s**2/5 - s/7)
    m.add_exchange(a, a, [1], -1)
    def run(**limits):
        c = glc.high_temperature(m, algorithm="clusters", order=4, arithmetic=mode, limits=limits)
        c.add_observable("q", glc.onsite([s**2+s]))
        return c.run()
    same(run(), run(classical_reference=True, thermal_graphs=False, selection_rules=False))


@pytest.mark.parametrize("mode", arithmetic)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_reuse_pruning_and_parallelism(mode, n):
    m = square(n)
    def run(workers=1, **limits):
        c = glc.high_temperature(m, algorithm="clusters", order=4, arithmetic=mode, limits=limits)
        c.add_observable("q", glc.spin([1, 2, 3]))
        return c.run(threads=workers)
    r = run()
    for option in (dict(kernel_cache_bytes=0), dict(thermal_graphs=False),
                   dict(selection_rules=False), dict(thermal_graphs=False, selection_rules=False)):
        control = run(**option)
        same(r, control)
        if option.get("selection_rules") is False:
            assert control["cluster_count"] > r["cluster_count"]
    if glc.has_openmp:
        same(r, run(2, parallel_enumeration=False))


@pytest.mark.skipif(not glc.has_openmp, reason="needs OpenMP")
def test_parallel_enumeration_and_stable_prefixes():
    m = square(1)
    def run(p, workers):
        c = glc.high_temperature(m, algorithm="clusters", order=p)
        c.add_observable("m", glc.spin(Z))
        return c.run(threads=workers)
    a, b = run(8, 1), run(8, 3)
    assert b["enumeration"]["worker_threads"] > 1
    assert a["series"] == b["series"]
    prefix = run(6, 1)
    for name in a.series_names:
        check(prefix.series(name), a.series(name).coefficients[:prefix.series(name).order+1])


@pytest.mark.parametrize("mode", arithmetic)
def test_basis_rotations_and_ising_axis_reversal(mode):
    def run(spec, sign):
        m = glc.model()
        a = m.add_site(glc.classical_ising(axis=[0, 0, sign]))
        b = m.add_spin(spec, onsite=x*x+y/5)
        m.add_exchange(a, b, [0], [[0]*3, [0]*3, [2, 1, 0]])
        m.set_field(a, [1, 0, 1])
        c = glc.high_temperature(m, order=5, arithmetic=mode)
        c.add_observable("m", glc.spin([1, 1, 1]))
        return c.run()
    rotated = glc.classical_spin(2, embedding=[[F(3, 5), F(-4, 5)], [F(4, 5), F(3, 5)], [0, 0]])
    same(run(glc.classical_planar(), 1), run(rotated, -1))


@pytest.mark.parametrize("spin", [0.5, 1, F(5, 2)])
def test_conversion_preserves_physical_model_and_handles(spin):
    q = glc.model(field=[0, 0, 1], mu_b=2)
    a = q.add_spin(spin, onsite=-z**2/5 + (x*x-y*y)/20 + z**6/100)
    b = q.add_spin(1, position=[.5], g=3, field=[0, 0, 2])
    link = q.add_exchange(a, b, [0], -1)
    target = glc.as_classical_ising(q)
    assert target.get_onsite(a)(Z) == F(-19, 100)
    assert target.get_onsite(a)(X) == F(1, 20)
    c = glc.high_temperature(target, algorithm="clusters", order=3)
    c.add_observable("bond", glc.bond_energy(link))
    assert c.site_map()["sites"][1]["spin_index"] == 1
    assert "scalar_ising" in c.describe()
    q.set_field(b, X)
    q.set_onsite(a, x*x)
    target.set_g(a, 4)
    r = c.run()
    assert r["classical"]["fields"] == [[2], [12]]
    assert r.energy_per_cell.coefficients[0] == pytest.approx(-.19)
    assert glc.high_temperature(target, order=2).run()["classical"]["fields"] == [[8], [12]]
    assert q.get_onsite(a) == x*x
    assert "classical_schema" not in glc.high_temperature(q, order=2).request()["model"]
    q.add_spin(1)
    with pytest.raises(ValueError, match="changed"):
        glc.high_temperature(target, order=3)
    same(r, c.run())


def test_descriptors_and_conversion_maps():
    cell = glc.unit_cell([1])
    a, b = cell.add_site([0]), cell.add_site([.5])
    q = glc.model(cell, spin={a: .5, b: 1})
    q.add_exchange(a, b, [0], 3)
    ising = glc.as_classical_ising(q, axis={a: [1, 1, 1], b: [1, -1, -1]})
    r = glc.high_temperature(ising, algorithm="clusters", order=3).run()
    assert r["classical"]["links"][0]["J"][0][0] == pytest.approx(-1)
    assert r["classical"]["kernel"] == "scalar_ising"
    for make in (glc.as_classical, glc.as_classical_heisenberg,
                 lambda m: glc.as_classical_planar(m, normal={a: Z, b: X})):
        r = glc.high_temperature(make(q), algorithm="clusters", order=3).run()
        assert r["classical"]["kernel"] == "sphere_moments"
    descriptors = {a: glc.classical_ising(), b: glc.classical_planar(normal=Y)}
    mixed = glc.as_classical(q, spin=descriptors)
    for kw in ("sites", "spin"):
        direct = glc.model(cell, **{kw: descriptors})
        direct.add_exchange(a, b, [0], 3)
        same(glc.high_temperature(mixed, order=3).run(), glc.high_temperature(direct, order=3).run())
    with pytest.raises(ValueError):
        glc.as_classical(q, spin={a: glc.classical_ising()})
    with pytest.raises(ValueError):
        glc.as_classical_ising(q, axis={a: X})
    with pytest.raises(ValueError):
        glc.as_classical(q, spin=glc.classical_spin(4))


def test_disallow_inference_from_matrices_and_blocks():
    q = glc.model()
    a, b = [q.add_spin(.5, onsite=[[1, 0], [0, 1]]) for _ in range(2)]
    with pytest.raises(ValueError, match=r"sites \[0, 1\]"):
        glc.as_classical(q)
    out = glc.as_classical_planar(q, onsite={a: x*x, b: None})
    assert out.get_onsite(b) is None
    assert out.get_onsite(a) == x*x
    with pytest.raises(ValueError, match="polynomial"):
        out.set_onsite(b, [[1, 0], [0, 1]])
    local = glc.model()
    block = glc.block()
    block.add_spin(.5)
    local.add_site(block)
    with pytest.raises(ValueError, match="ungrouped"):
        glc.as_classical(local)
    with pytest.raises(ValueError, match="ungrouped"):
        raw = glc.model()
        raw.add_local([[0, 0], [0, 1]], {})
        glc.as_classical(raw)


def test_products_sum_in_physical_orientation_but_keep_probe_identity():
    q = glc.model()
    a, b = q.add_spin(1), q.add_spin(1)
    link = q.add_exchange(a, b, [0], [[0, 3, 0], [0]*3, [0]*3])
    q.add_product(b, "sy", a, "sx", [0], -1)
    m = glc.as_classical_ising(q, axis={a: X, b: Y})
    c = glc.high_temperature(m, order=3)
    c.add_observable("original", glc.bond_energy(link))
    r = c.run()
    assert r["classical"]["links"][0]["J"] == [[2]]
    check(r.energy_per_cell, [0, -4, 0])
    check(r.expectation("original", per="cell"), [0, -6, 0])
    check(r.susceptibility("original", per="cell"), [0, 9, 0])


@pytest.mark.parametrize("mode", arithmetic)
def test_supercell_and_wrapped_ising(mode):
    m = square(1)
    tiled, image = glc.supercell(m, [2, 2])
    assert image(m.cell.sites[0], [1, 1]).index == 3
    c = glc.high_temperature(m, order=5, arithmetic=mode).run()
    d = glc.high_temperature(tiled, order=5, arithmetic=mode).run()
    check(d.energy, c.energy.coefficients)
    tube = glc.cylinder(m, axis=[1, 0], wrap=[0, 4])
    g = glc.high_temperature(tube.model, order=5, arithmetic=mode).run()
    # One additional winding plaquette per four sites at the fourth power.
    assert g.log_partition().coefficients[4] - c.log_partition().coefficients[4] == pytest.approx(.25)


@pytest.mark.parametrize("mode", arithmetic)
def test_roundtrip(mode, tmp_path):
    m = isolated(glc.classical_ising(axis=[3, 4, 0]), onsite=x**2/5, field=[1, 2, 3])
    a = m.cell.sites[0]
    m.add_exchange(a, a, [1], -1)
    calc = glc.high_temperature(m, order=4, field_order=4, arithmetic=mode)
    calc.add_observable("m", glc.moment(Y))
    r = calc.run(threads=1)
    path = tmp_path/"input.json"
    path.write_text(json.dumps(glc.native_input(calc.request())))
    same(r, glc.run(path))
    same(r, glc.run(calc.request()))
    dest = tmp_path/"result.json"
    r.save(dest)
    same(r, glc.Result.load(dest))
    assert "classical" in r.describe() and "experimental" not in r.describe()
    if os.environ.get("GLC_TEST_BINARY"):
        cli = json.loads(subprocess.check_output([os.environ["GLC_TEST_BINARY"], "run", path]))
        assert cli["series"] == r["series"]
    if mode == "floating":
        check(r.variance("m").truncate(2), r.susceptibility("m").coefficients[1:])
    else:
        with pytest.raises(ValueError):
            r.variance("m")


def test_onsite_constant_and_moment_susceptibility():
    m = glc.model()
    a = m.add_site(glc.classical_spin(4))
    m.set_g(a, 2)
    m.set_field(a, [0, 0, 0, 1])
    u = glc.spin_components(4)
    m.set_onsite(a, 5*sum(v*v for v in u))
    c = glc.high_temperature(m, order=4)
    c.add_observable({"a": glc.spin([0, 0, 0, 1]), "b": glc.moment([0, 0, 0, 1])})
    r = c.run()
    check(r.energy, [5, -1, 0, F(1, 6)])
    check(r.susceptibility("a", "b"), [0, F(1, 2), 0, -F(1, 4)])
    check(r.expectation({"a": 2, "b": -1}), [0]*4)


@exact
def test_rational_boundaries():
    m = isolated(glc.classical_planar(normal=[3, 4, 0]), onsite=Decimal("0.5")*z**2)
    c = glc.high_temperature(m, order=3, arithmetic="rational")
    check(c.run().energy, [F(1, 4), -F(1, 32), 0])
    for spec, match in [(glc.classical_ising(axis=[1, 1, 1]), "irrational"),
                        (glc.classical_ising(axis=[0, 0, 1.0]), "binary float")]:
        with pytest.raises(ValueError, match=match):
            glc.high_temperature(isolated(spec), order=4, arithmetic="rational").run()
    with pytest.raises(ValueError, match="binary float"):
        glc.high_temperature(square(1, -1.0), order=4, arithmetic="rational").run()
    with pytest.raises(ValueError, match="one observable"):
        c.add_observable({"a": glc.spin(X), "b": glc.spin(Y)})


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "4"])
def test_invalid_dimensions(bad):
    with pytest.raises(ValueError):
        glc.classical_spin(bad)


@pytest.mark.parametrize("spec", [glc.classical_ising(axis=[0]*3), glc.classical_planar(normal=[0]*3),
                                  glc.classical_spin(2, embedding=[[1, 1], [0, 0], [0, 0]]),
                                  glc.classical_spin(1, embedding=[[2]])])
def test_invalid_frames(spec):
    c = glc.high_temperature(isolated(spec), order=3)
    for call in (c.describe, c.run):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("fun", [
    lambda m: glc.high_field(m, order=2),
    lambda m: glc.local_product(m, order=2),
    lambda m: glc.ising(m, axes=[Z], order=2),
    lambda m: glc.frequency_moments(m, order=4),
    lambda m: glc.high_temperature(m, order=3, backend="spin"),
    lambda m: glc.high_temperature(m, order=3, backend="local"),
    lambda m: glc.high_temperature(m, order=3).add_frequency_moments({'z': glc.spin(Z)}, powers=[2]),
    lambda m: glc.high_temperature(m, order=3).add_covariances(),
    lambda m: glc.high_temperature(m, order=3).add_dynamical_structure_factor({"z": glc.spin(Z)}),
    lambda m: glc.high_temperature(m, order=3).add_observable("q", glc.onsite([[[1]]])),
    lambda m: glc.high_temperature(m, order=3).add_observable("q", glc.spin([1, 0])),
    lambda m: glc.high_temperature(m, order=3).add_observable("q", glc.operator(m.cell.sites[0], "x")),
    lambda m: m.add_spin(1),
    lambda m: m.add_spin(glc.classical_spin(4)),
    lambda m: m.set_onsite(m.cell.sites[0], glc.spin_components(2)[0]),
])
def test_unsupported_routes_fail(fun):
    with pytest.raises((ValueError, TypeError)):
        fun(isolated(glc.classical_heisenberg()))


@pytest.mark.parametrize("key", ["max_support_workspace_bytes", "max_local_workspace_bytes",
                                 "max_clusters"])
def test_early_limit_errors(key):
    with pytest.raises(RuntimeError):
        glc.high_temperature(square(1), order=5, algorithm="clusters", limits={key: 1}).run()


@pytest.mark.parametrize("key", ["max_states", "typo", "thermal_half_powers"])
def test_unsupported_limit_rejected(key):
    with pytest.raises(ValueError, match=key):
        glc.high_temperature(square(1), order=3, limits={key: 1}).run()


@pytest.mark.parametrize("change", [
    lambda c: c["model"].update(classical_schema="v2"),
    lambda c: c["model"]["sites"][0].update(spin=1),
    lambda c: c["model"]["sites"][0].update(axis=Z, normal=X),
    lambda c: c["model"]["sites"][0]["onsite"]["terms"][0].update(powers=[0, 1, -1]),
    lambda c: c["model"]["sites"][0]["onsite"]["terms"][0].update(powers=[1, 2]),
    lambda c: c["model"]["sites"][0].update(field=[0]),
    lambda c: c["expansion"].update(kind="ising"),
    lambda c: c.update(observable={"kind": "spin", "name": "m", "direction": Z, "bad": 1}),
    lambda c: c.update(typo=1),
])
def test_direct_request_rejects_bad_inputs(change):
    m = isolated(glc.classical_heisenberg(), onsite=z*z)
    cfg = glc.high_temperature(m, order=3).request()
    change(cfg)
    with pytest.raises(ValueError):
        glc.run(cfg)

@pytest.mark.parametrize("mode", arithmetic)
def test_square_ising_matches_independent_quantum_engine(mode):
    cell = glc.unit_cell([1, 0], [0, 1])
    cell.add_site([0, 0])
    q = glc.model(cell, spin=.5)
    q.add_exchange(glc.neighbours(cell), [[0]*3, [0]*3, [0, 0, -4]])
    order = 10 if mode == "rational" else 8
    def run(model, scale, arithmetic=mode):
        c = glc.high_temperature(model, order=order, arithmetic=arithmetic,
                                 algorithm=None if model is q else "clusters",
                                 limits=dict(max_clusters=750000))
        c.add_observable("M", glc.spin([0, 0, scale]))
        return c.run(threads=1)
    reference = run(q, 2)
    same(reference, run(square(1), 1))
    if mode == "rational":
        # Repeated cancellation of log(cosh) in trees used to shift the
        # order-ten heat coefficient by about 170 double-precision ulps.
        floating = run(square(1), 1, arithmetic="floating")
        for name in reference.series_names:
            for i, value in enumerate(reference.series(name).coefficients):
                if i == 0 and reference.series(name).log_offset:
                    continue
                target = float(value)
                assert abs(floating.series(name).coefficients[i]-target) <= 4*math.ulp(target)


@pytest.mark.parametrize("mode", arithmetic)
def test_scalar_bond_among_vector_bonds_with_field_and_source(mode):
    m = glc.model(field=[-1, 2, -1])
    a = m.add_spin(glc.classical_ising(axis=X))
    b = m.add_spin(glc.classical_ising(axis=Y), onsite=y/3)
    c = m.add_spin(glc.classical_planar())
    ab = m.add_exchange(a, b, [0], [[0, 2, 0], [0]*3, [0]*3])
    m.add_exchange(b, c, [0], 1)
    m.add_exchange(c, a, [0], -1)
    def run(reference):
        calc = glc.high_temperature(m, order=5, field_order=4, arithmetic=mode,
                                    limits=dict(classical_reference=reference))
        calc.add_observable("link", glc.bond_energy(ab))
        return calc.run()
    same(run(False), run(True))


@pytest.mark.parametrize("spec", [glc.classical_ising(axis=[3, 4, 0]),
                                  glc.classical_planar(normal=[1, -2, 3]),
                                  glc.classical_heisenberg()])
@pytest.mark.parametrize("reference", [False, True])
def test_large_radial_constant(spec, reference):
    radial = x*x+y*y+z*z
    m = isolated(spec, onsite=1000*radial)
    c = glc.high_temperature(m, order=6, limits={"classical_reference": reference})
    c.add_observable("unit", glc.onsite([radial]))
    r = c.run()
    assert coefficients(r.energy) == (1000, 0, 0, 0, 0, 0)
    assert coefficients(r.expectation("unit")) == (1, 0, 0, 0, 0, 0)
    assert coefficients(r.susceptibility("unit")) == (0,)*6


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("mode", arithmetic)
def test_constant_shift_does_not_erase_small_anisotropy(mode, sign):
    epsilon = F(1, 1024)
    def run(shift):
        m = isolated(glc.classical_heisenberg(), onsite=shift*(x*x+y*y+z*z)+epsilon*z*z)
        a = m.cell.sites[0]
        m.add_exchange(a, a, [1], -1)
        c = glc.high_temperature(m, order=4, arithmetic=mode)
        c.add_observable("A", glc.onsite([z*z]))
        return c.run()
    r, base = run(sign*1000), run(0)
    assert coefficients(r.expectation("A"))[1] == pytest.approx(float(-4*epsilon/45), abs=1e-18)
    check(r.expectation("A"), coefficients(base.expectation("A")))
    check(r.susceptibility("A"), coefficients(base.susceptibility("A")))
    assert coefficients(r.energy)[1:] == pytest.approx(coefficients(base.energy)[1:], abs=1e-17)


@pytest.mark.parametrize("mode", arithmetic)
@pytest.mark.parametrize("mask", range(1, 8))
def test_mixed_connected_weights_against_full_powers(mode, mask):
    # All subgraphs of one physical triangle. Equality on every subset
    # implies equality of each weight by inclusion-exclusion, including
    # repeated visits to a link and source insertions on the same link.
    m = glc.model(field=[1, -1, 1])
    a = m.add_spin(glc.classical_ising(axis=[3, 4, 0]), onsite=3*x*x)
    b = m.add_spin(glc.classical_planar(), onsite=y/2)
    c = m.add_spin(glc.classical_heisenberg(), onsite=z**2/3)
    links = []
    for i, (u, v) in enumerate(((a, b), (b, c), (c, a))):
        if (1 << i) & mask:
            links.append(m.add_exchange(u, v, [0], [[0, i+1, 0], [0, 0, 1], [-1, 0, 0]]))
    def run(reference):
        calc = glc.high_temperature(m, order=4, arithmetic=mode, field_order=4,
                                    limits=dict(classical_reference=reference, thermal_graphs=False,
                                                selection_rules=False))
        calc.add_observable("B", glc.bond_energy(links))
        return calc.run()
    same(run(False), run(True))


@pytest.mark.parametrize("mode", arithmetic)
def test_four_component_tensor_and_bond_observable(mode):
    m = glc.model()
    a = m.add_spin(glc.classical_spin(4))
    b = m.add_spin(glc.classical_spin(4))
    j = [[0]*4 for _ in range(4)]
    j[1][3] = 2
    link = m.add_exchange(a, b, [0], j)
    c = glc.high_temperature(m, order=4, arithmetic=mode)
    c.add_observable("B", glc.bond_operator([link.bond.reversed()], tuple(zip(*j))))
    r = c.run()
    check(r.expectation("B"), r.energy.coefficients)
    # <B²>=1/4 and <B⁴>=16*(3/(4*6))²=1/4. The beta³ coefficient
    # is (<B⁴>-3<B²>²)/(2! * number of sites).
    check(r.susceptibility("B"), [0, F(1, 8), 0, F(1, 64)])
    c = glc.high_temperature(m, order=2, arithmetic=mode)
    c.add_observable("dot", glc.bond_operator([link.bond], 1))
    check(c.run().susceptibility("dot"), [0, F(1, 8)])


def test_permutation_of_sources_and_physical_scale():
    def run(scale, reverse):
        m = square(2, -scale)
        a = m.cell.sites[0]
        m.set_field(a, [0, scale, 0])
        probes = {"y": glc.spin(Y), "Q": glc.onsite([x**2-y**2]), "x": glc.spin(X)}
        c = glc.high_temperature(m, order=5)
        c.add_observable(dict(reversed(probes.items())) if reverse else probes)
        return c.run()
    r = run(1, False)
    for unit in (1, 8, F(1, 4)):
        scaled = run(unit, True)
        for a in r.observable_names:
            check(scaled.expectation(a), [v*unit**k for k, v in enumerate(coefficients(r.expectation(a)))])
            for b in r.observable_names:
                check(scaled.susceptibility(a, b), [v*unit**max(0, k-1)
                      for k, v in enumerate(coefficients(r.susceptibility(a, b)))])


def test_graph_and_workspace_diagnostics():
    r = glc.high_temperature(square(1), algorithm="clusters", order=6).run()
    d = r["classical"]
    assert d["max_prepared_table_rows"] == 2
    assert d["max_worker_table_rows"] >= 1
    assert 0 < d["cache_hits"] < r["cluster_count"]
    assert d["cache_hits"] + d["evaluated_weights"] == sum(d["supports_by_size"]) == r["cluster_count"]
    assert min(d["worker_seconds"].values()) >= 0
    # A worker unable to construct the largest graph must fail, even when
    # enough workspace is available for every projected site and link.
    budget = d["shared_bytes_estimate"] + d["worker_bytes_estimate"] // 2
    with pytest.raises(RuntimeError, match="graph"):
        glc.high_temperature(square(1), algorithm="clusters", order=6,
                             limits=dict(max_local_workspace_bytes=budget)).run()


@pytest.mark.skipif(glc.has_exact, reason="exercise standalone build without GMP")
def test_no_implicit_floating_fallback():
    with pytest.raises(ValueError, match="EXACT|GMP|rational"):
        glc.high_temperature(square(1), order=2, arithmetic="rational").run()


@pytest.mark.parametrize("mode", arithmetic + (["quad"] if glc.has_quad else []))
@pytest.mark.parametrize("source", ["field", "link", "no_source"])
def test_xy_currents_triangle(mode, source):
    # Both senses of winding around a frustrated loop, unequal bonds, sine
    # and cosine components, constant shifts and odd field derivatives.
    model = glc.model()
    a = model.add_spin(glc.classical_spin(2), field=[1, -1, 0], onsite=3+x/2)
    b = model.add_spin(glc.classical_spin(2), field=[-1, 2, 0])
    c = model.add_spin(glc.classical_spin(2), field=[0, 1, 0])
    ab = model.add_exchange(a, b, [0], 1)
    model.add_exchange(c, b, [0], -2)
    model.add_exchange(a, c, [0], -1)

    def run(p=5, **limits):
        calc = glc.high_temperature(model, algorithm="clusters", order=p, arithmetic=mode,
                                    field_order=2 if source == "no_source" else 4,
                                    limits=limits)
        if source == "field":
            calc.add_observable("s", glc.onsite([1+x, y-2*x, x+y]))
        elif source == "link":
            calc.add_observable("s", glc.bond_operator(ab.bond.reversed(), -1))
        result = calc.run(threads=1)
        assert result["classical"]["kernel"] in calc.describe()
        return result

    fast = run()
    assert fast["classical"]["kernel"] == "xy_currents"
    cartesian = run(xy_currents=False)
    assert cartesian["classical"]["kernel"] == "sphere_moments"
    same(fast, cartesian)
    direct = run(4, classical_reference=True, selection_rules=False, thermal_graphs=False)
    assert direct["classical"]["kernel"] == "reference"
    same(run(4), direct)


@pytest.mark.parametrize("mode", ["floating"] + (["quad"] if glc.has_quad else []))
@pytest.mark.parametrize("selected", [True, False])
def test_xy_currents_mixed_and_selected(mode, selected):
    m = glc.model(field=[.125, -.25, .5])
    # The two local planes are different. The projected exchange is scalar.
    a = m.add_spin(glc.classical_spin(2, embedding=[[1, 0], [0, 1], [0, 0]]))
    b = m.add_spin(glc.classical_spin(2, embedding=[[0, 0], [1, 0], [0, 1]]))
    j = [[0, 1, 0], [0, 0, 1], [0, 0, 0]]
    link = m.add_exchange(a, b, [0], j)
    m.add_exchange(b, a, [1], tuple(zip(*j)))

    def run(enabled):
        calc = glc.high_temperature(m, order=5, arithmetic=mode,
                                    limits={"xy_currents": enabled})
        probes = {"u": glc.spin([1, 2, 0], weights=[1, -1]), "v": glc.spin([0, 1, 2]),
                  "e": glc.bond_energy(link)}
        if selected:
            calc.add_expectation(probes)
            calc.add_susceptibility("u", "v")
            calc.add_susceptibility("e", "u")
        else:
            calc.add_observable(probes)
        return calc.run(threads=1)

    fast = run(True)
    assert fast["classical"]["kernel"] == "xy_currents"
    same(fast, run(False))
    assert any(fast.susceptibility("u", "v").coefficients)


@pytest.mark.parametrize("kind", ["tensor", "link_probe", "onsite", "site_probe", "mixed"])
def test_xy_currents_fallback(kind):
    m = glc.model()
    a = m.add_spin(glc.classical_spin(2), onsite=x*y if kind == "onsite" else None)
    b = m.add_spin(glc.classical_spin(3 if kind == "mixed" else 2))
    j = [[1, 1e-25, 0], [0, 1, 0], [0, 0, 1]]
    link = m.add_exchange(a, b, [0], j if kind == "tensor" else 1)
    calc = glc.high_temperature(m, order=4, limits={"xy_currents": True})
    if kind == "link_probe":
        calc.add_observable("B", glc.bond_operator(link.bond, j))
    if kind == "site_probe":
        calc.add_observable("Q", glc.onsite([x*y, y*y]))
    assert calc.run()["classical"]["kernel"] == "sphere_moments"


@exact
def test_xy_chain_exact_transfer_integral():
    # Independently expand u = I1(beta)/I0(beta), then use
    # 2 chi/beta = (1+u)/(1-u). No connected graph calculation in the target.
    n = 16
    m = isolated(glc.classical_spin(2))
    i, = m.cell.sites
    m.add_exchange(i, i, [1], -1)
    calc = glc.high_temperature(m, algorithm="clusters", order=n, arithmetic="rational")
    calc.add_observable("s", glc.spin(Y))
    r = calc.run(threads=1)
    z = [F(1, 4**(k//2)*math.factorial(k//2)**2) if k%2 == 0 else F(0)
         for k in range(n+1)]
    u, chi = [], []
    for k in range(n):
        u.append((k+1)*z[k+1] - sum(z[j]*u[k-j] for j in range(1, k+1)))
        chi.append((int(k == 0)+u[k])/2 + sum(u[j]*chi[k-j] for j in range(1, k+1)))
    check(r.energy, [-v for v in u])
    check(r.susceptibility("s"), [0]+chi[:-1])


@pytest.mark.parametrize("mode", arithmetic)
def test_xy_currents_zero_exchange_and_static_control(mode):
    # The scalar bond appears only in the measurement. Both a nonzero
    # variance and its first power must survive the zero coupling.
    m = glc.model()
    a = m.add_spin(glc.classical_planar())
    link = m.add_exchange(a, a, [1], 0)
    calc = glc.high_temperature(m, algorithm="clusters", order=4, arithmetic=mode)
    calc.add_observable("b", glc.bond_operator(link.bond, 1))
    if mode == "floating":
        calc.add_static_structure_factor({"s": glc.spin(X)})
    r = calc.run()
    assert r["classical"]["kernel"] == "xy_currents"
    check(r.susceptibility("b"), [0, F(1, 2), 0, 0])
    if mode == "floating":
        assert r["static_calculation"]["classical"]["marked_supports"] > 0
        check(r.variance("s"), [F(1, 2), 0, 0, 0, 0])


@pytest.mark.parametrize("seed", [37, 86, 101, 208])
@exact
def test_xy_currents_exact_inequivalent_sites(seed):
    rng = random.Random(seed)
    m = glc.model()
    def weight():
        return F(rng.randint(-4, 4), 3)
    sites = [m.add_spin(glc.classical_spin(2), field=[weight(), weight(), 0])
             for i in range(4)]
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2)):
        m.add_exchange(sites[i], sites[j], [0], weight())
    source = glc.onsite([weight()*x + weight()*y for _ in sites])

    def run(**limits):
        c = glc.high_temperature(m, algorithm="clusters", order=5, arithmetic="rational", limits=limits)
        c.add_observable("s", source)
        return c.run(threads=1)
    fast = run()
    assert fast["classical"]["kernel"] == "xy_currents"
    same(fast, run(xy_currents=False, thermal_graphs=False, selection_rules=False))


@pytest.mark.parametrize("mode", arithmetic + (["quad"] if glc.has_quad else []))
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_classical_algorithm_roundtrip(n, mode, tmp_path):
    m = square(n)
    probe = glc.spin(Z if n == 1 else [1] + [0]*(max(n, 3)-1))

    def calculate(algorithm=None):
        c = glc.high_temperature(m, order=4, algorithm=algorithm, arithmetic=mode,
                                 symmetry=glc.has_spglib, field_order=4)
        c.add_observable("m", probe)
        request = c.request()
        expected = "clusters" if algorithm == "ordinary" else algorithm
        assert request["expansion"].get("algorithm") == expected
        result = c.run(threads=1)
        assert result["input"]["expansion"].get("algorithm") == expected
        assert result["classical"]["kernel"] in c.describe()
        return result

    default = calculate()
    assert default["algorithm"] == "renormalized"
    assert default["classical"]["kernel"] == ("renormalized_scalar" if n == 1 else "renormalized_vector")
    assert "experimental" not in default["classical"]
    for choice in ("auto", "renormalized"):
        r = calculate(choice)
        assert r["algorithm"] == default["algorithm"]
        assert r["series"] == default["series"]
    for choice in ("clusters", "ordinary"):
        r = calculate(choice)
        assert r["algorithm"] == "clusters"
        assert "supports_by_size" in r["classical"]
        same(r, default)
    path = tmp_path / "auto.json"
    default.save(path)
    loaded = type(default).load(path)
    assert loaded["algorithm"] == "renormalized"
    same(loaded, default)


@pytest.mark.parametrize("n", [1, 3])
def test_legacy_vertex_requests_and_cli(n, tmp_path):
    m = square(n)
    legacy = glc.experimental.renormalized_high_temperature(m, order=4)
    request = legacy.request()
    assert request["expansion"]["algorithm"] == "experimental_renormalized"
    saved = glc.run(request)
    assert saved["classical"]["experimental"]
    assert saved["algorithm"] == "experimental_renormalized"
    assert saved["series"] == glc.high_temperature(m, order=4).run()["series"]
    for code, resolved in [(None, "renormalized"), ("auto", "renormalized"),
                           ("ordinary", "clusters"), ("clusters", "clusters"),
                           ("renormalized", "renormalized"),
                           ("experimental_renormalized", "experimental_renormalized")]:
        exp = request["expansion"]
        if code is None:
            exp.pop("algorithm")
        else:
            exp["algorithm"] = code
        result = glc.run(request)
        assert result["algorithm"] == resolved
        assert result["input"]["expansion"] == exp
        same(result, saved)
        if "GLC_TEST_BINARY" in os.environ:
            path = tmp_path / "cluster.json"
            path.write_text(json.dumps(request))
            cli = json.loads(subprocess.check_output([os.environ["GLC_TEST_BINARY"], "run", path]))
            assert cli["algorithm"] == resolved
            assert cli["classical"]["kernel"] == result["classical"]["kernel"]
            assert cli["series"] == result.to_dict()["series"]


@pytest.mark.parametrize("mode", ["floating"] + (["quad"] if glc.has_quad else []))
@pytest.mark.parametrize("spatial", ["static", "kubo", "both"])
def test_classical_auto_decides_after_measurements(mode, spatial):
    def calc(algorithm):
        c = glc.high_temperature(square(2), order=4, algorithm=algorithm, arithmetic=mode)
        c.add_expectation("a", glc.spin(X))
        if algorithm != "clusters":
            assert "renormalized_vector" in c.describe()
        if spatial in ("static", "both"):
            c.add_covariances(momenta=[[.125, .375]])
        if spatial in ("kubo", "both"):
            c.add_susceptibility("a", spatial=True)
        return c

    forced = calc("clusters").run()
    for choice in (None, "auto"):
        auto = calc(choice)
        assert "xy_currents" in auto.describe()
        r = auto.run()
        assert r["algorithm"] == "clusters"
        assert r["classical"]["kernel"] == "xy_currents"
        assert r["series"] == forced["series"]
        if spatial in ("static", "both"):
            assert r["static_calculation"]["classical"]["kernel"] == "sphere_moments"
            assert r["static_structure"] == forced["static_structure"]
        if spatial in ("kubo", "both"):
            q = [.125, .375]
            assert r.susceptibility("a", momentum=q).coefficients == forced.susceptibility(
                "a", momentum=q).coefficients
    explicit = calc("renormalized")
    for call in (explicit.describe, explicit.run, lambda: glc.run(explicit.request())):
        with pytest.raises((ValueError, RuntimeError), match="static_structure|spatial"):
            call()


@pytest.mark.parametrize("key,value", [
    ("classical_reference", False), ("classical_reference", True),
    ("xy_currents", True), ("xy_currents", False), ("kernel_cache_bytes", 0),
    ("thermal_graphs", False), ("thermal_orbits", True), ("selection_rules", False),
    ("parallel_enumeration", False), ("thermal_parallel_prepare", True)])
def test_classical_cluster_controls_are_respected(key, value):
    m = square(2)
    limits = {key: value}

    def calc(method):
        return glc.high_temperature(m, order=4, algorithm=method, limits=limits)

    r = calc(None).run()
    assert r["algorithm"] == "clusters"
    assert r["series"] == calc("clusters").run()["series"]
    for call in (calc("renormalized").describe, calc("renormalized").run):
        with pytest.raises(ValueError, match=key):
            call()


def test_classical_selection_is_strict_and_quantum_is_unchanged():
    m = square(1)
    with pytest.raises(ValueError, match="algorithm"):
        glc.high_temperature(m, order=4, algorithm="renormalised")
    with pytest.raises(ValueError, match="algorithm"):
        glc.high_temperature(m, order=4, algorithm="sites")
    req = glc.high_temperature(m, order=4).request()
    req["expansion"]["algorithm"] = "typo"
    with pytest.raises(ValueError, match="algorithm"):
        glc.run(req)
    q = glc.model()
    q.add_spin(.5)
    for method in ("ordinary", "renormalized", "auto"):
        with pytest.raises(ValueError, match="algorithm"):
            glc.high_temperature(q, order=3, algorithm=method)
    assert "algorithm" not in glc.high_temperature(q, order=3).request()["expansion"]
    # A common resource limit is enforced by the selected solver, never retried.
    for method in (None, "auto", "renormalized"):
        with pytest.raises((RuntimeError, ValueError), match="renormalized blocks exceed max_clusters"):
            glc.high_temperature(m, order=6, algorithm=method, limits={"max_clusters": 1}).run()
    c = glc.high_temperature(m, order=6, algorithm="clusters", limits={"max_clusters": 5})
    with pytest.raises((RuntimeError, ValueError), match="max_clusters"):
        c.run()


def test_default_heisenberg_order_twelve_pressure():
    calc = glc.high_temperature(square(3), order=12, symmetry=glc.has_spglib)
    calc.add_observable("m", glc.spin("x"))
    r = calc.run(threads=1)
    assert r["classical"]["kernel"] == "renormalized_vector"
    last = F(-479360606, 27152760009375)
    for series, exact in [(r.log_partition(), last), (r.energy, -12*last),
                          (r.entropy(), -11*last), (r.heat_capacity(), 132*last),
                          (r.susceptibility("m"), F(1159405664, 19892131875))]:
        assert series.coefficients[-1] == float(exact)
