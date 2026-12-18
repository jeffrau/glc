"""Site-count pruning for centered onsite perturbations."""
from math import sqrt

import pytest

import glc
from glc.experimental import frequency_moments

Z = [0, 0, 1]
X = [1, 0, 0]


def zz(j):
    return [[0, 0, 0], [0, 0, 0], [0, 0, j]]


def agree(lhs, rhs):
    assert lhs.series_names == rhs.series_names
    for key in lhs.series_names:
        assert lhs.series(key).coefficients == pytest.approx(
            rhs.series(key).coefficients, rel=0, abs=2e-13)
    zero = (0,) * (lhs.order + 1)
    for key in lhs.hopping.keys() | rhs.hopping.keys():
        assert lhs.hopping.get(key, zero) == pytest.approx(
            rhs.hopping.get(key, zero), rel=0, abs=2e-13)


@pytest.mark.parametrize("k", [1, 2, 3, 5, 7])
def test_triangular_gamma_scale(k):
    # Independent scalar vacuum and uniform one-flip recurrences on both
    # 36- and 37-site tori. A connected contribution needs <=5 sites.
    exact = (3, 0, -4/3, 0, -8/27, 0, 12008/212625, 0, -5197240703/112521150000)
    cell = glc.unit_cell([1, 0], [.5, sqrt(3)/2], coordinates="fractional")
    cell.add_site([0, 0])
    m = glc.model(cell, spin=.5, field=[2*k, 0, 0])
    m.add_exchange(glc.neighbours(cell), zz(-1))
    calc = glc.ising(m, order=8, axes=[Z], algorithm="sites", symmetry=glc.has_spglib and k != 3,
                     limits={"max_clusters": 250})
    calc.add_excitations()
    r = calc.run(threads=1)
    assert r["site_onsite_bound"] and r["site_support_limit"] == 5
    assert r["cluster_count"] == 245
    gap = r.band_series([0, 0]).coefficients
    assert [x / k**n for n, x in enumerate(gap)] == pytest.approx(exact, rel=0, abs=2e-14)
    for (_, _, delta), row in r.hopping.items():
        x, y, _ = delta
        distance = max(abs(x), abs(y), abs(x+y))
        assert not any(row[:2*distance])


def chain(spin=.5, long_field=1.4):
    m = glc.model(field=[.27, -.11, long_field])
    a = m.add_spin(spin)
    m.add_exchange(a, a, [1], zz(-.35))
    return m, a


@pytest.mark.parametrize("spin", [.5, 1, 1.5])
@pytest.mark.parametrize("order", [3, 4])
def test_hopping_and_static_observables(spin, order):
    m, a = chain(spin)
    link = m.cell.bond(a, a, [1])
    for op in [glc.spin(Z), glc.spin(X), glc.bond_operator(link, 1)]:
        c = glc.ising(m, axes=[Z], order=order, algorithm="sites", auxiliary_field=.15)
        c.add_observable("q", op)
        c.add_excitations()
        cfg = c.request()
        r = c.run()
        assert r["site_support_limit"] == order//2+1
        assert r["site_onsite_bound"]
        for controls in (dict(selection_rules=False), dict(site_graphs=False),
                         dict(compact_states=False), dict(reference_certificate=False)):
            ref = glc.run(dict(cfg, limits=controls))
            agree(r, ref)
            if "selection_rules" in controls:
                assert not ref["site_onsite_bound"]
                assert ref["cluster_count"] == order+1
            if "reference_certificate" in controls:
                # Keep full enumeration for screening but clean each prefix.
                assert ref["site_onsite_bound"] and ref["site_support_limit"] == order+1
    assert any(abs(x) > 1e-6 for x in r.energy.coefficients[3::2])


def test_mixed_cell_local_frames_and_nonadjacent_levels():
    # Inequivalent sites, x and z quantization axes, non-nearest local
    # level transitions on the second spin. One perturbation changes
    # one site even if the level number changes by two.
    m = glc.model()
    a = m.add_spin(.5, field=[2, .1, 0])
    b = m.add_spin(1, [.5], field=[.2, 0, 2],
                   onsite=[[0, 0, .1j], [0, 0, 0], [-.1j, 0, 0]])
    j = [[0, 0, -.2], [0, 0, 0], [0, 0, 0]]
    m.add_exchange(a, b, [0], j)
    m.add_exchange(a, b, [-1], j)
    c = glc.ising(m, axes=[X, Z], order=5, algorithm="sites")
    c.add_excitations()
    r = c.run(threads=2 if glc.has_openmp else 1)
    assert r["site_onsite_bound"] and r["site_support_limit"] == 3
    agree(r, glc.run(dict(c.request(), limits={"site_charge_pruning": False})))


@pytest.mark.parametrize("mode", ["static", "dynamics", "bond", "diagonal"])
def test_probes_and_unrestricted_series(mode):
    m, a = chain()
    c = glc.ising(m, axes=[Z], order=5, algorithm="sites")
    if mode == "static":
        c.add_static_response(glc.spin([.2, 0, 1]))
        c.add_static_structure_factor({"q": glc.spin([1, .3, .5])}, momenta=[[.23]])
    elif mode == "dynamics":
        c.add_excitations(momenta=[[.32]])
        c.add_dynamical_structure_factor({"x": glc.spin(X)})
    elif mode == "bond":
        c.add_observable("q", glc.bond_operator(m.cell.bond(a, a, [1]), 1))
    else:
        c.add_observable("q", glc.spin(Z))
    r = c.run()
    ref = glc.run(dict(c.request(), limits={"selection_rules": False}))
    agree(r, ref)
    assert r["site_support_limit"] == (3 if mode in ("dynamics", "bond") else 2)
    if mode == "static":
        for delta in range(6):
            assert r.correlation(0, 0, [delta]) == pytest.approx(
                ref.correlation(0, 0, [delta]), rel=0, abs=2e-13)


@pytest.mark.parametrize("bond", [False, True])
def test_onsite_perturbation_moment_support(bond):
    m, a = chain()
    probes = {"x": glc.spin([1, 0, .3])}
    if bond:
        probes["b"] = glc.bond_operator(m.cell.bond(a, a, [1]), 1)

    def solve(**limits):
        c = glc.ising(m, axes=[Z], order=4, limits=limits)
        return frequency_moments(c, probes, powers=[0, 1, 4])
    r = solve()
    assert r["cluster_count"] == 3 + int(bond)
    for control in (solve(selection_rules=False), solve(reference_certificate=False)):
        assert control["cluster_count"] == 5 + int(bond)
        for left in probes:
            for right in probes:
                for p in r.powers:
                    for d in [-1, 0, 2, 7]:
                        x = r.frequency_moment_at(left, p, right, delta=[d], connected=False)
                        y = control.frequency_moment_at(left, p, right, delta=[d], connected=False)
                        assert x.coefficients == pytest.approx(y.coefficients, rel=0, abs=2e-13)


@pytest.mark.parametrize("j", [
    [[0, 0, .1], [0, 0, 0], [0, 0, -.4]],  # conditional single-site change
    [[.001, 0, 0], [0, 0, 0], [0, 0, -.4]],  # genuine pair
])
def test_two_site_residual_excluded(j):
    m = glc.model(field=[.2, .1, 1.2])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], j)
    c = glc.ising(m, axes=[Z], order=4, algorithm="sites")
    c.add_excitations()
    r = c.run()
    assert not r["site_onsite_bound"]
    agree(r, glc.run(dict(c.request(), limits={"selection_rules": False})))


def test_diagonal_exchange_in_reference_field_is_a_perturbation():
    m, a = chain()
    c = glc.high_field(m, reference_fields=[[0, 0, 1.5]], order=4, algorithm="sites")
    assert not c.run()["site_onsite_bound"]


def test_linear_counterterm_without_active_sites():
    m = glc.model(field=[.15, 0, 1.2])
    m.add_spin(.5)
    c = glc.ising(m, axes=[Z], algorithm="sites", order=1, auxiliary_field=.27)
    r = c.run()
    assert r["site_support_limit"] == r["cluster_count"] == 0
    assert r.energy.coefficients == pytest.approx((-.735, .135), rel=0, abs=1e-15)
    agree(r, glc.run(dict(c.request(), limits={"selection_rules": False})))


def test_separated_but_inconclusive_reference():
    # The sum of the two smallest gaps lies below the upper one-particle
    # gap. No resonance occurs, but a global lower bound cannot prove that.
    m = glc.model()
    a = m.add_spin(.5, field=[.1, 0, 1])
    b = m.add_spin(.5, [.5], field=[.3, 0, 2.7])
    for delta in [[0], [-1]]:
        m.add_exchange(a, b, delta, zz(-.1))
    c = glc.ising(m, axes=[Z, Z], order=4, algorithm="sites")
    c.add_excitations()
    r = c.run()
    assert r["site_onsite_bound"] and r["site_support_limit"] == 5
    ref = glc.run(dict(c.request(), limits={"selection_rules": False}))
    assert r["cluster_count"] == ref["cluster_count"]
    agree(r, ref)


@pytest.mark.parametrize("graphs", [True, False])
def test_preserve_resonance_and_vacuum_guards(graphs):
    # A chain domain of any length costs one gap. At order one the
    # two-site screen would be lost if the visit bound alone were used.
    m, a = chain(long_field=0)
    c = glc.ising(m, axes=[Z], order=1, algorithm="sites", limits={"site_graphs": graphs})
    c.add_excitations()
    with pytest.raises(RuntimeError, match="resonance"):
        c.run()
    # Individual flips have positive cost. Flipping both sites of this
    # finite ferromagnet costs zero and invalidates the reference.
    m = glc.model(field=[.2, 0, 0])
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], zz(-1))
    with pytest.raises((ValueError, RuntimeError), match="ground|degener|vacuum|reference"):
        glc.ising(m, axes=[Z, Z], order=2, algorithm="sites",
                  limits={"site_graphs": graphs}).run()
