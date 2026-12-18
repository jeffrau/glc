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
