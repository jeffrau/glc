"""Site-count pruning for centered onsite perturbations."""
from fractions import Fraction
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


@pytest.mark.parametrize("graphs", [False, True])
def test_onsite_interacting_gap_through_24(graphs):
    # Two coupled spins in a uniform tilted field. Relative to the bare
    # vacuum the singlet stays at 2. The symmetric block has diagonal
    # (0, 2, 3) and nearest off-diagonals -lambda/sqrt(2).
    m = glc.model(field=[1, 0, 1.5])
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], zz(-1))
    calc = glc.ising(m, order=24, axes=[Z, Z], algorithm="sites", limits={"site_graphs": graphs})
    calc.add_excitations()
    r = calc.run(threads=1)
    assert r["site_onsite_bound"] and r["site_support_limit"] == 13

    # Solve E(E-2)(E-3) = lambda^2 (E-3/2) recursively in exact fractions.
    def root(bare):
        e = [Fraction(bare)]
        slope = 3*bare**2 - 10*bare + 6
        for n in range(1, 13):
            rhs = e[n-1] - (Fraction(3, 2) if n == 1 else 0)
            square = sum(e[i]*e[n-i] for i in range(1, n))
            cube = sum(e[i]*e[j]*e[n-i-j] for i in range(1, n) for j in range(1, n-i))
            e.append((rhs - (3*bare-5)*square - cube) / slope)
        return [float(e[i//2]) if i % 2 == 0 else 0.0 for i in range(25)]

    vacuum, symmetric = root(0), root(2)
    diagonal = r.hopping[0, 0, (0, 0, 0)]
    hopping = r.hopping[0, 1, (0, 0, 0)]
    for n, (e0, e1) in enumerate(zip(vacuum, symmetric)):
        singlet = 2 if n == 0 else 0
        assert r.energy.coefficients[n] == pytest.approx((e0 - (1.75 if n == 0 else 0))/2,
                                                         abs=2e-14, rel=0)
        assert diagonal[n] == pytest.approx((e1 + singlet)/2 - e0, abs=2e-14, rel=0)
        assert hopping[n] == pytest.approx((e1 - singlet)/2, abs=2e-14, rel=0)


@pytest.mark.parametrize("spin", [.5, 1.5])
def test_onsite_capacity_and_saved_bands(spin, tmp_path):
    # One spin has gap sqrt(1 + lambda^2) and E0 = -S times that gap.
    m = glc.model(field=[1, 0, 1])
    m.add_spin(spin)

    def solve(order, excited):
        c = glc.ising(m, order=order, axes=[Z], algorithm="sites")
        if excited:
            c.add_excitations()
        return c.run(threads=1)

    expected = [0.0] * 48
    expected[0] = 1.0
    for n in range(2, 48, 2):
        expected[n] = expected[n-2] * (3-n) / n
    ground = solve(47, False)
    pole = solve(45, True)
    assert ground["site_support_limit"] == pole["site_support_limit"] == 23
    assert ground.energy.coefficients == pytest.approx([-spin*x for x in expected], abs=2e-14, rel=0)
    path = tmp_path / "pole.json"
    pole.save(path)
    loaded = glc.Result.load(path)
    branch, = loaded.band_branches([[0]])[0]["branches"]
    assert branch["energy"] == pytest.approx(expected[:46], abs=2e-14, rel=0)
    assert loaded.band_series([0]).coefficients == pytest.approx(expected[:46], abs=2e-14, rel=0)
    for n, excited in [(46, True), (48, False), (10**9, True)]:
        with pytest.raises(ValueError, match="induced-site"):
            solve(n, excited)


@pytest.mark.parametrize("graphs", [False, True])
def test_high_order_keeps_unrestricted_reference_screen(graphs):
    # A reversed domain costs 1-r/20. Sizes through 12 are stable, but
    # the unrestricted order-24 screen must catch the degeneracy at r=20.
    m = glc.model(field=[.25, 0, -.05])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], zz(-1))
    c = glc.ising(m, axes=[Z], order=24, algorithm="sites",
                  limits=dict(site_graphs=graphs, max_clusters=2))
    with pytest.raises(ValueError, match="screening 24 sites"):
        c.run()

    m, _ = chain(long_field=0)
    c = glc.ising(m, axes=[Z], order=24, algorithm="sites",
                  limits=dict(site_graphs=graphs, max_clusters=2))
    c.add_excitations()
    with pytest.raises(ValueError, match="screening 25 sites"):
        c.run()


@pytest.mark.parametrize("limits", [{"reference_certificate": False}, {"selection_rules": False},
                                    {"site_charge_pruning": False}, {}])
def test_order_24_requires_both_onsite_and_certificate(limits):
    m = glc.model(field=[.25, 0, 1])
    a = m.add_spin(.5)
    j = zz(-.5)
    if not limits:
        j[0][0] = 1e-12  # Even a small exchange in V needs the general site count.
    m.add_exchange(a, a, [1], j)
    c = glc.ising(m, axes=[Z], order=24, algorithm="sites", limits=dict(limits, max_clusters=2))
    c.add_excitations()
    with pytest.raises(ValueError, match="screening 25 sites"):
        c.run()


def test_order_24_reference_field_and_transverse_expectation():
    # Both splits give H = -Sz - lambda Sx. The onsite operator can
    # supply one end of a return path, and <Sx> = -dE/dlambda.
    m = glc.model(field=[1, 0, 1])
    m.add_spin(.5)
    pure = glc.high_field(m, order=24, algorithm="sites", reference_fields=[Z]).run()
    c = glc.ising(m, axes=[Z], order=24, algorithm="sites")
    c.add_observable("x", glc.spin(X))
    measured = c.run()
    assert pure["site_support_limit"] == 12
    assert measured["site_support_limit"] == 13
    assert pure.energy.coefficients == pytest.approx(measured.energy.coefficients, abs=2e-14, rel=0)
    expected = [-i * x for i, x in enumerate(pure.energy.coefficients)][1:]
    assert measured.expectation("x").coefficients[:-1] == pytest.approx(expected, abs=2e-14, rel=0)
    assert abs(expected[-1]) > .08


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
