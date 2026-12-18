"""Thermal coefficient stability and structural zeros across public solver routes."""
from itertools import product
from math import fsum

import pytest

import glc


Z = [0, 0, 1]
ZZ = [[0, 0, 0], [0, 0, 0], [0, 0, -1]]
THREADS = 2 if glc.has_openmp else 1


def close(a, b):
    assert tuple(a) == pytest.approx(tuple(b), abs=2e-13, rel=0)


@pytest.mark.skipif(not glc.has_spglib, reason="order-nine cubic test uses spatial orbits")
@pytest.mark.parametrize("d,h,tail", [
    (0.5, 0.25, (6.846230540473983, 40.85771666645736, 74.76448802704158)),
    (-0.5, 0.5, (56.68132144490169, 196.13680222146014, 615.084286360439957)),
])
def test_cubic_prefix_and_energy_derivatives(d, h, tail):
    # Simple cubic spin one, J=1. Butera and Pernici, Table IX, expanding
    # the crystal field and longitudinal field along with beta (HT196).
    def calculation(n, shift=0):
        m = glc.model(glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1]))
        local = [[d-h+shift, 0, 0], [0, shift, 0], [0, 0, d+h+shift]]
        a = m.add_spin(1, [0, 0, 0], onsite=local)
        bonds = [m.cell.bond(a, a, delta) for delta in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
        m.add_exchange(bonds, ZZ)
        c = glc.high_temperature(m, order=n, symmetry=True)
        return c, {"A": glc.onsite({a: local}), "B": glc.bond_operator(bonds, ZZ)}

    short, _ = calculation(8)
    c, probes = calculation(9)
    long = c.run(threads=1).log_partition().coefficients
    close(long[7:], tail)
    close(short.run(threads=1).log_partition().coefficients, long[:9])
    shifted, _ = calculation(8, -2*d/3)
    close(shifted.run(threads=THREADS).log_partition().coefficients[2:], long[2:9])

    c.add_observable(probes)
    r = c.run(threads=THREADS)
    close(r.log_partition().coefficients, long)
    a, b = [r.expectation(k).coefficients for k in probes]
    aa, ab, bb = [r.susceptibility(x, y).coefficients
                  for x, y in [("A", "A"), ("A", "B"), ("B", "B")]]
    close((-fsum([a[n-1], b[n-1]])/n for n in range(1, 10)), long[1:])
    close((fsum([aa[n-1], 2*ab[n-1], bb[n-1]])/(n*(n-1)) for n in range(2, 10)), long[2:])


def test_matrix_products_and_free_markers():
    # The I factor on the right must not force a second copy of the bond.
    # The two probes on this same support have different partial traces.
    x, y = [[0, 1], [1, 0]], [[0, -1j], [1j, 0]]
    z, identity = [[1, 0], [0, -1]], [[1, 0], [0, 1]]
    m = glc.model()
    a = m.add_local([[0, 0], [0, 0]], {"X": x, "Y": y, "Z": z, "I": identity},
                    physical_spins=1)
    bond = m.cell.bond(a, a, [1])
    m.add_product(bond, "Z", "I", coefficient=-0.5)
    probes = dict(x=glc.operator(a, "X"), y=glc.operator(a, "Y"),
                  z=glc.operator(a, "Z"), zi=glc.product(bond, "Z", "I"),
                  xx=glc.product(bond, "X", "X"))

    def compute(full, named):
        limits = dict(thermal_exact_zeros=not full, thermal_compensated_sums=not full,
                      thermal_half_powers=not full, local_graphs=not full,
                      split_components=not full, selection_rules=not full)
        c = glc.high_temperature(m, order=4, limits=limits)
        if named:
            c.add_observable(probes)
            c.add_covariances(momenta=[[0]])
        return c.run(threads=1 if full else THREADS)

    expected = compute(True, True)
    result = compute(False, True)
    for r in (compute(True, False), compute(False, False), expected, result):
        close(r.log_partition().coefficients[1:], [0, 1/8, 0, -1/192])
    for name in probes:
        close(result.expectation(name).coefficients, expected.expectation(name).coefficients)
    for i, j in product(probes, repeat=2):
        close(result.susceptibility(i, j).coefficients, expected.susceptibility(i, j).coefficients)
        close(result.covariance(i, j).coefficients, expected.covariance(i, j).coefficients)
    close(result.expectation("zi").coefficients, [0, 0.5, 0, -1/24])
    close(result.covariance("x", "y").coefficients, [0, 0.5j, 0, -1j/24, 0])
    close(result.covariance("zi", "z").coefficients, [1, 0, -1/4, 0, 1/24])


@pytest.mark.skipif(not glc.has_exact, reason="exact arithmetic unavailable")
def test_spin_half_against_exact_and_mixed_backends():
    m = glc.model(field=[0, 0, 1])
    a = m.add_spin(0.5)
    m.add_exchange(a, a, [1], [[1, 0, 0], [0, 1, 0], [0, 0, -2]])

    def solve(backend, arithmetic, order, **limits):
        c = glc.high_temperature(m, order=order, backend=backend, arithmetic=arithmetic,
                                 limits=limits)
        c.add_observable("z", glc.spin(Z))
        return c.run(threads=1)

    exact = solve("spin", "rational", 6)
    for backend, order in product(("spin", "local"), (5, 6)):
        for half in (False, True):
            r = solve(backend, "floating", order, thermal_half_powers=half,
                      thermal_order_bound_zeros=half)
            for name in ("energy", "heat_capacity_over_kB", "entropy_over_kB", "log_partition"):
                # The constant log(2) lives in the separate exact log offset.
                k = int(name in ("entropy_over_kB", "log_partition"))
                actual = r.series(name+"_per_site").coefficients[k:]
                target = exact.series(name+"_per_site").coefficients[k:k+len(actual)]
                close(actual, map(float, target))
            for which in ("expectation", "susceptibility"):
                target = getattr(exact, which)("z").coefficients[:order]
                close(getattr(r, which)("z").coefficients, map(float, target))


@pytest.mark.parametrize("delta, last_chi", [
    (5.5, -3956585466930343780258642246749997 / 3519742167407627247550464000),
    (16, -25634879721647904398869433277271808899 / 13426750821714886656000),
])
def test_unscaled_alternating_chain(delta, last_chi):
    # The rational kernel gives the displayed [beta^19] chi and M=0.
    # With large exchanges, a spurious first derivative used to trip the
    # linked-weight guard before the physical susceptibility was returned.
    cell = glc.unit_cell([1])
    a, b = cell.add_site([0]), cell.add_site([.5])
    m = glc.model(cell, spin=.5)
    m.add_exchange(a, b, [0], 1 + delta)
    m.add_exchange(b, a, [1], 1 - delta)
    calc = glc.high_temperature(m, order=20, symmetry=glc.has_spglib)
    calc.add_observable("z", glc.spin(Z))
    r = calc.run(threads=THREADS)
    assert r.expectation("z").coefficients == (0.,) * 20
    chi = r.susceptibility("z").coefficients
    assert chi[:3] == (0., .25, -.125)
    assert chi[-1] == pytest.approx(last_chi, rel=1e-12)
    assert r["forbidden_weight_relative_residual"] <= 1e-9


@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("field_order", [2, 5])
def test_tiny_symmetry_breaking_terms_survive(backend, field_order):
    def response(field, direction):
        m = glc.model(field=field)
        m.add_spin(.5)
        c = glc.high_temperature(m, order=6, backend=backend, field_order=field_order)
        c.add_observable("q", glc.spin(direction))
        return c.run()

    # The linear and cubic responses of a single spin follow from log cosh.
    # Use equality here, since even a tiny absolute tolerance could hide zero.
    h = 2.**-100
    r = response([0, 0, h], Z)
    assert r.expectation("q").coefficients[1] == h / 4
    if field_order > 2:
        assert r.field_derivative("q", 3).coefficients[4] == -h / 8
    # Large transverse field, probe with a tiny even component.
    assert response([2, 0, 0], [h, 0, 1]).expectation("q").coefficients[1] == h / 2


@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("half", [False, True])
def test_mixed_dimension_thermal_parity(backend, half):
    # A complex exchange, two different local dimensions, no conserved Sz.
    # R leaves x even and y,z odd. Time reversal makes all three odd.
    m = glc.model()
    a, b = m.add_spin(1), m.add_spin(.5)
    m.add_exchange(a, b, [0], [[1.25, 0, 0], [0, 1.75, -.25], [0, .75, 2.25]])
    probes = dict(x=glc.spin([1, 0, 0]), z=glc.spin(Z), mix=glc.spin([1, 0, 1]),
                  xx=glc.bond_operator([m.cell.bond(a, b, [0])],
                                       [[1, 0, 0], [0, 0, 0], [0, 0, 0]]))

    def solve(enabled, higher):
        limits = dict(thermal_half_powers=half, thermal_exact_zeros=enabled)
        if backend == "spin":
            limits.update(thermal_path_weights=False, thermal_graphs=False,
                          sector_blocks=half, thermal_spin_flip=False)
        else:
            limits.update(split_components=half, local_graphs=False)
        c = glc.high_temperature(m, order=8, backend=backend,
                                 field_order=5 if higher else 2, limits=limits)
        if higher:
            c.add_observable("mix", probes["mix"])
        else:
            c.add_observable(probes)
            c.add_covariances(momenta=[[0]])
        return c.run()

    r, raw = solve(True, False), solve(False, False)
    for name in ("x", "z", "mix"):
        assert r.expectation(name).coefficients == (0.,) * 8
        assert r.susceptibility(name, "xx").coefficients == (0.,) * 8
    assert r.expectation("xx").coefficients[1] != 0
    assert r.covariance("x", "z").coefficients == (0j,) * 9
    assert r.susceptibility("mix", "x").coefficients[1] != 0
    for i, j in product(probes, repeat=2):
        close(r.susceptibility(i, j).coefficients, raw.susceptibility(i, j).coefficients)
        close(r.covariance(i, j).coefficients, raw.covariance(i, j).coefficients)
    r, raw = solve(True, True), solve(False, True)
    for k in (1, 3, 5):
        assert r.field_derivative("mix", k).coefficients == (0.,) * 9
    for k in (2, 4):
        actual = r.field_derivative("mix", k).coefficients
        assert actual[k] != 0
        close(actual, raw.field_derivative("mix", k).coefficients)


def test_antiunitary_preserves_imaginary_ordered_covariance():
    # Both operators are even under ordinary reversal, but have opposite
    # signs under T. Tr(A B exp(-beta H)) = 2i (exp(-beta) - 1).
    m = glc.model()
    site = m.add_local([[1, 0, 0], [0, 0, 0], [0, 0, 1]], {
        "A": [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
        "B": [[0, -1j, 0], [1j, 0, 1j], [0, -1j, 0]],
    }, physical_spins=1)
    c = glc.high_temperature(m, order=6)
    c.add_observable({op: glc.operator(site, op) for op in ("A", "B")})
    r = c.run()
    assert r.susceptibility("A", "B").coefficients == (0.,) * 6
    assert r.covariance("A", "B").coefficients[1] == -2j / 3
    assert r.covariance("B", "A").coefficients[1] == 2j / 3


@pytest.mark.parametrize("backend", ["spin", "local"])
def test_small_longitudinal_field_on_exchange_chain(backend):
    h = 2.**-42
    m = glc.model(field=[0, 0, h])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1.)
    calc = glc.high_temperature(m, order=5, backend=backend)
    calc.add_observable("z", glc.spin(Z))
    r = calc.run()
    assert r.expectation("z").coefficients[:3] == (0., h / 4, -h / 8)


@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("epsilon", [0., 2.**-42])
def test_explicit_internal_action_before_source_filter(backend, epsilon):
    # Swap the first two levels with the last two. Neither default
    # reversal preserves H. The custom action preserves H for epsilon=0
    # and negates Q, so it cannot be used for scalar graph reuse.
    def diag(values):
        return [[v if i == j else 0 for j in range(len(values))]
                for i, v in enumerate(values)]

    swap = [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]]
    action = dict(enabled=True, action="explicit", generators=[
        dict(rotation=diag([1]*3), local=[dict(U=swap)])])
    h = diag([-3 + epsilon, 2, -3, 2])
    q = diag([1, 1.25, -1, -1.25])
    even = diag([1, 0, 1, 0])
    m = glc.model()
    if backend == "spin":
        a = m.add_spin(1.5, onsite=h)
        odd_probe, even_probe = glc.onsite({a: q}), glc.onsite({a: even})
    else:
        a = m.add_local(h, {"q": q, "e": even}, physical_spins=1)
        odd_probe, even_probe = glc.operator(a, "q"), glc.operator(a, "e")

    def run(symmetry, mode):
        calc = glc.high_temperature(m, order=8, symmetry=symmetry,
                                    field_order=4 if mode == "higher" else 2,
                                    limits=dict(thermal_compensated_sums=False))
        calc.add_observable("q", odd_probe)
        if mode == "mixed":
            calc.add_observable("e", even_probe)
        return calc.run()

    for mode in ("single", "mixed", "higher"):
        r = run(action, mode)
        control = run(False, mode)
        # Within the spatial acceptance tolerance, but a physically
        # nonzero first derivative must survive the exact check.
        if epsilon:
            assert r.expectation("q").coefficients[1] == -epsilon / 4
        else:
            assert r.expectation("q").coefficients == (0.,)*8
        close(r.expectation("q").coefficients, control.expectation("q").coefficients)
        close(r.susceptibility("q").coefficients, control.susceptibility("q").coefficients)
        assert r.susceptibility("q").coefficients[1] == 41 / 32
        if mode == "mixed":
            assert r.expectation("e").coefficients[0] == .5
            if not epsilon:
                assert r.susceptibility("q", "e").coefficients == (0.,)*8
            close(r.susceptibility("q", "e").coefficients,
                  control.susceptibility("q", "e").coefficients)
        if mode == "higher":
            if not epsilon:
                assert r.field_derivative("q", 3).coefficients == (0.,)*9
            close(r.field_derivative("q", 4).coefficients,
                  control.field_derivative("q", 4).coefficients)
