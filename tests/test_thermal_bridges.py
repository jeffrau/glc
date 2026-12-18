"""Differential checks of single-use bridges against ordinary thermal traces."""
from fractions import Fraction

import pytest

import glc

X, Y, Z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
WORKERS = 2 if glc.has_openmp else 1
EXACT = pytest.mark.skipif(not glc.has_exact, reason="GMP unavailable")


def solve(m, source, order, *, rational=False, threads=1, symmetry=False, **limits):
    calc = glc.high_temperature(m, order=order, symmetry=symmetry, limits=limits,
                                arithmetic="rational" if rational else "floating")
    calc.add_observable("q", source)
    return calc.run(threads=threads).to_dict()


def check(fast, full, exact=False):
    assert fast["bridge_response_kernels"] > 0
    assert full["bridge_response_kernels"] == 0
    assert fast["finite_traces"] < full["finite_traces"]
    if exact:
        assert fast["series"] == full["series"]
    else:
        assert fast["series"].keys() == full["series"].keys()
        for name, row in fast["series"].items():
            assert row["coefficients"] == pytest.approx(
                full["series"][name]["coefficients"], abs=2e-13, rel=0)


def teeth():
    m = glc.model()
    a, b = m.add_spin(.5, [0]), m.add_spin(.5, [.5])
    m.add_exchange(a, a, [1], 1)
    m.add_exchange(a, b, [0], -1)
    m.add_exchange(b, a, [1], -1)
    return m


@EXACT
@pytest.mark.parametrize("axis,weights", [(Z, [1, 1]), (Z, [1, -1]), (X, [2, -1])])
def test_several_bridges_cycles_and_same_site_insertions(axis, weights):
    m = teeth()
    q = glc.spin(axis, weights=weights)
    n = 8
    full = solve(m, q, n, rational=True, thermal_bridge_responses=False)
    fast = solve(m, q, n, rational=True, threads=WORKERS, symmetry=glc.has_spglib)
    check(fast, full, exact=True)
    # Exercise alternative graph and orbit storage and the noncommuting
    # staggered channel. The latter differs from beta times its variance.
    alt = solve(m, q, n, thermal_sparse_weights=False, kernel_cache_bytes=0)
    check(alt, solve(m, q, n, thermal_bridge_responses=False, kernel_cache_bytes=0))
    for name in ("observable_per_site", "susceptibility_per_site", "energy_per_site"):
        expected = [float(Fraction(x)) for x in full["series"][name]["coefficients"]]
        assert alt["series"][name]["coefficients"] == pytest.approx(expected, abs=2e-13, rel=0)


@pytest.mark.parametrize("axis", [X, Y, Z])
def test_mixed_spin_and_anisotropic_exchange(axis):
    m = glc.model()
    a, b = m.add_spin(1, [0]), m.add_spin(.5, [.5])
    J = [[.5, 0, 0], [0, -.25, 0], [0, 0, .75]]
    m.add_exchange(a, b, [0], J)
    m.add_exchange(b, a, [1], .5)
    q = glc.spin(axis, weights=[1, -2])
    check(solve(m, q, 7, threads=WORKERS), solve(m, q, 7, thermal_bridge_responses=False))


def test_local_axes_and_endpoint_orientation():
    # z on A, x on B. The transverse 2x2 block need not be diagonal.
    m = glc.model()
    a, b = m.add_spin(.5, [0]), m.add_spin(.5, [.5])
    j = [[0, .25, -.5], [0, .125, .375], [.75, 0, 0]]
    m.add_exchange(a, b, [0], j)
    m.add_exchange(b, a, [1], [list(row) for row in zip(*j)])
    q = glc.onsite({a: [[.5, 0], [0, -.5]], b: [[0, -.75], [-.75, 0]]})
    check(solve(m, q, 8, threads=WORKERS), solve(m, q, 8, thermal_path_weights=False))


@pytest.mark.parametrize("reason", ["field", "cross", "masked", "tilted", "bond"])
def test_fallback(reason):
    m = glc.model()
    a = m.add_spin(.5, [0], field=[0, 0, .125 if reason == "field" else 0])
    b = m.add_spin(.5, [.5])
    j = [[1, 0, 1e-24 if reason == "cross" else 0], [0, 1, 0], [0, 0, 1]]
    m.add_exchange(a, b, [0], j)
    m.add_exchange(b, a, [1], 1)
    q = glc.spin([1, 0, 1] if reason == "tilted" else Z,
                 weights=[1, 0 if reason == "masked" else 1])
    if reason == "bond":
        q = glc.bond_operator([m.cell.bond(a, b, [0])], j)
    r = solve(m, q, 6)
    assert r["bridge_response_kernels"] == 0
    assert r["series"] == solve(m, q, 6, thermal_bridge_responses=False)["series"]


@EXACT
def test_exact_fallback_and_zero_longitudinal_exchange():
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
    q = glc.spin(Z)
    check(solve(m, q, 8, rational=True),
          solve(m, q, 8, rational=True, thermal_bridge_responses=False), exact=True)
    assert solve(m, glc.spin([1, 0, 1]), 6, rational=True)["bridge_response_kernels"] == 0
