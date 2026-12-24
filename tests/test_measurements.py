"""Synthetic sum rules and analytic checks of postprocessing from saved results."""
from math import factorial, pi, sqrt

import pytest

import glc


@pytest.mark.parametrize("sign,peak", [(-1, 0), (1, .5)])
def test_ising_chain_second_moment(sign, peak, tmp_path, monkeypatch):
    cell = glc.unit_cell([2])
    a = cell.add_site([0])
    m = glc.model(cell, spin=.5)
    m.add_exchange(a, a, [1], [[0,0,0], [0,0,0], [0,0,sign]])
    c = glc.high_temperature(m, order=6)
    c.add_observable("z", glc.spin([0,0,1]))
    r = c.run()
    # <S_0 S_r> = (-sign*tanh(beta/4))^|r| / 4
    # xi^2 = a^2 u/(1-u)^2 = exp(beta)-1 for a=2, u=tanh(beta/4).
    xi2 = r.correlation_length_squared("z", momentum=[peak])
    assert xi2.variable == "beta"
    assert xi2.coefficients == pytest.approx([0] + [1/factorial(k) for k in range(1, 7)])
    assert r.correlation_length("z", momentum=[peak], at=.2, order=2) == pytest.approx(sqrt(.22))
    with pytest.raises(ValueError, match="peak"):
        r.correlation_length("z", momentum=[.5-peak], at=.2)
    path = tmp_path/"chain.json"
    r.save(path)
    monkeypatch.setattr(glc._native, "thermal_covariance_json", lambda *a: pytest.fail("rerun"))
    saved = glc.Result.load(path)
    assert saved.correlation_length_squared("z", momentum=[peak]).coefficients == xi2.coefficients
    table = saved.connected_correlations("z", "z")
    assert set(table) == {(i, 0, 0) for i in range(-6, 7)}
    for i in range(-6, 7):
        row = table[i, 0, 0]
        assert row[abs(i)] == pytest.approx((-sign/4)**abs(i)/4)
        assert row == saved.connected_correlation(("z", 0), ("z", 0), [i])
    assert saved.correlation("z", "z", [7], connected=True) == (0j,)*7


def saved_structure_factor(*orders, stored=None):
    """Onsite and three unit displacements, starting at order two."""
    deltas = ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1])
    rows = [dict(a=0, b=0, delta=d, coefficients=[[v, 0.] for v in (0., 0., *values)])
            for d, values in zip(deltas, zip(*orders))]
    points = [] if stored is None else [
        dict(q=[0], tensor_series=[[[[x, 0.]]] for x in (0., 0., *stored)])]
    order = 1 + len(orders)
    return glc.Result(dict(
        schema_version=1, software_version="test", backend="ising", computed_order=order,
        sites_per_cell=1, series={},
        input=dict(model=dict(dimension=3, sites=[dict(position=[0, 0, 0])], bonds=[]),
                   expansion=dict(kind="ising", order=order),
                   static_structure=dict(momenta=[p["q"] for p in points], probes=[dict(name="Sz")])),
        static_structure=dict(channels=["Sz"], momenta=points, covariance=rows,
                              components=[dict(channel=0, id="spin_0", position=[0, 0, 0])])))


@pytest.mark.parametrize("stored", [None, [2e-17], [-2e-17]])
def test_length_rejects_cancellation_in_saved_or_reconstructed_factor(stored):
    r = saved_structure_factor([3*.1, -.1, -.1, -.1], stored=stored)
    before = r.to_dict()
    assert r.variance("Sz").coefficients[2] != 0
    with pytest.raises(ValueError, match="vanishing structure factor"):
        r.correlation_length_squared("Sz")
    with pytest.raises(ValueError, match="vanishing structure factor"):
        r.correlation_length("Sz", at=.1)
    assert r.to_dict() == before


def test_length_resolves_large_sums_before_testing_for_cancellation():
    # Each small contribution rounds away when added directly to 1.
    n, small = 4096, 2.**-54
    r = saved_structure_factor([1., small, 0., -1. - n*small])
    rows = r["static_structure"]["covariance"]
    rows[1:3] = [dict(rows[1], delta=[k, 0, 0]) for k in range(1, n+1)]
    with pytest.raises(ValueError, match="vanishing structure factor"):
        r.correlation_length_squared("Sz")


def test_length_uses_saved_fourier_value_when_resolved():
    r = saved_structure_factor([.3 + 1e-9, -.1, -.1, -.1], stored=[1e-9])
    assert r.correlation_length_squared("Sz").coefficients[0] == pytest.approx(-.1/2e-9, rel=1e-13)


@pytest.mark.parametrize("scale", [1e-24, 1., 1e12])
def test_length_keeps_resolved_small_coefficients(scale):
    row = [(3*.1 + 1e-9)*scale] + [-.1*scale]*3
    r = saved_structure_factor(row)
    # A small S is meaningful even when the ratio is large.
    assert r.correlation_length_squared("Sz").coefficients[0] == pytest.approx(-.1/2e-9, rel=1e-6)
    # Small numerator and denominator in a complex linear combination.
    tiny = saved_structure_factor([0., scale, 0., 0.])
    assert tiny.correlation_length_squared({"Sz": 1e-12j}, direction=[1]).coefficients == (.5,)


def test_length_requires_a_regular_ratio_after_cancellation():
    r = saved_structure_factor([3*.1, -.1, -.1, -.1], [0.]*4, [1., 0., 0., 0.])
    # The curvature starts at order two and S starts at order four.
    with pytest.raises(ValueError, match="no regular"):
        r.correlation_length_squared("Sz")


def test_length_cancels_shared_leading_noise_and_preserves_known_order():
    noise = [0., 3*.1, -.1, -2*.1]
    r = saved_structure_factor(noise, [0., 1e-19, 0., 0.], noise)
    length = r.correlation_length_squared("Sz")
    assert length.variable == "lambda" and length.order == 1
    assert length.coefficients == pytest.approx((1/6, 0.))
    # Projecting along x removes the cancellation from the numerator.
    with pytest.raises(ValueError, match="vanishing structure factor"):
        r.correlation_length_squared("Sz", direction=[1])


def test_projected_length_and_oblique_reciprocal_basis():
    cell = glc.unit_cell([2, 1], [0, 2])
    assert cell.reciprocal_vector([0, 1]) == pytest.approx([-pi/2, pi, 0])
    a = cell.add_site([0])
    m = glc.model(cell, spin=.5)
    m.add_exchange(a, a, [1], [[0,0,0], [0,0,0], [0,0,-1]])
    c = glc.high_temperature(m, order=4)
    c.add_static_structure_factor(glc.cartesian_spins())
    r = c.run()
    for direction, factor in (([7,0], 1), ([0,1], .25), ([-1,2], 0), (None, .625)):
        length = r.correlation_length_squared("Sz", direction=direction)
        assert length.coefficients == pytest.approx([0] + [factor/factorial(k) for k in range(1,5)])
    with pytest.raises(ValueError):
        r.correlation_length_squared("Sz", direction=[0,0])


@pytest.mark.parametrize("backend", ["spin", "local"])
def test_complex_order_and_thermal_sources(backend):
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    m = glc.model(cell, spin=.5, field=[0, 0, 2])
    c = glc.high_temperature(m, backend=backend, order=4)
    for name, p in glc.cartesian_spins(prefix="").items():
        c.add_observable(name, p)
    c.add_observable("mixed", glc.spin([2,0,-3]))
    r = c.run()
    mixed = {"x": 2, "z": -3}
    assert r.expectation(mixed).coefficients == pytest.approx(r.expectation("mixed").coefficients)
    assert r.susceptibility(mixed).coefficients == pytest.approx(r.susceptibility("mixed").coefficients)
    assert r.susceptibility("z", mixed).coefficients == pytest.approx(
        r.susceptibility("z", "mixed").coefficients)
    plus, minus = {"x": 1, "y": 1j}, {"x": 1, "y": -1j}
    tensor = r.covariance_tensor([plus, minus])
    assert tensor[0][0].coefficients == pytest.approx([.5, -.5, 0, 1/6, 0])
    assert tensor[1][1].coefficients == pytest.approx([.5, .5, 0, -1/6, 0])
    assert tensor[0][1].coefficients == pytest.approx([0]*5)
    assert r.correlation(plus, plus) == pytest.approx(r.variance(plus).coefficients)
    assert r.connected_correlation("z", "z", [50]) == (0j,)*5
    assert r.correlation({"z": 1j}, "z", [50]) == pytest.approx([0,0,-.25j,0,1j/6])
    assert r.physical_correlation("z", a, a, connected=True) == r.variance("z").coefficients
    with pytest.raises(ValueError, match="real"):
        r.susceptibility(plus)
    for invalid in ({}, {"z": float("nan")}, {("x", 3): 1}, {"y": True}):
        with pytest.raises(ValueError):
            r.variance(invalid)
    with pytest.raises(KeyError):
        r.variance({"missing": 0})


def test_polarized_spin_ladder_and_zero_wavevector():
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    m = glc.model(cell, spin=1, field=[0,0,2])
    c = glc.high_field(m, order=2)
    c.add_excitations()
    c.add_static_structure_factor(glc.cartesian_spins())
    c.add_dynamical_structure_factor(glc.cartesian_spins())
    r = c.run()
    before = r.to_dict()
    probes = {"plus": {"Sx": 1, "Sy": 1j}, "minus": {("Sx", a): 1, "Sy": -1j}}
    point, = r.spectrum([[0]], probes=probes)
    assert [p["band_weights"][0] for p in point["probes"]] == pytest.approx([0, 2])
    for sector in ("one", "static"):
        assert r.neutron_intensity([1], sector=sector).coefficients == pytest.approx([.5, 0, 0])
        with pytest.raises(ValueError, match="limiting direction"):
            r.neutron_intensity([0], sector=sector)
        assert r.neutron_intensity([0], sector=sector, direction=[0,0,1])(1) == pytest.approx(1)
    z, x = r.neutron_spectrum([[0], [1]], direction=[0,0,1], form_factor=lambda q: 1 + q/(2*pi))
    assert z["integrated_intensity"] == pytest.approx(1)
    assert x["integrated_intensity"] == pytest.approx(2)
    assert x["groups"][0]["energy"] == pytest.approx(2)
    with pytest.raises(ValueError, match="vanishing"):
        r.correlation_length_squared("Sz")
    assert r.to_dict() == before


def test_inequivalent_g_and_polarization():
    cell = glc.unit_cell([2,0], [1,1])
    a, b = cell.add_site([0]), cell.add_site([.25])
    m = glc.model(cell, spin=.5, field=[0,0,2], mu_b=.7)
    g1, g2 = [[2,.4,0], [.2,1,0], [0,0,2]], [[1,.3,0], [-.4,2,0], [0,0,1]]
    m.set_g(a, g1)
    m.set_g(b, g2)
    q = [1, 0]
    assert cell.reciprocal_vector(q) == pytest.approx([pi,-pi,0])
    # Moments perpendicular to (1,-1,0) have components (Mx+My)/sqrt(2) and Mz.
    expected = sum(.7**2*f**2*sum((g[0][i]+g[1][i])**2 for i in range(2))/8
                   for f, g in ((2, g1), (.25, g2)))
    for p in (glc.cartesian_spins(), glc.cartesian_moments()):
        c = glc.high_field(m, order=2)
        c.add_excitations()
        c.add_static_structure_factor(p)
        c.add_dynamical_structure_factor(p)
        r = c.run()
        ff = {a: lambda x: x*sqrt(2)/pi, b: .25}
        for sector in ("static", "one"):
            assert r.neutron_intensity(q, sector=sector, form_factor=ff)(1) == pytest.approx(expected/2)
        row, = r.neutron_spectrum([q], per="cell", form_factor=ff)
        assert row["integrated_intensity"] == pytest.approx(expected)
        with pytest.raises(ValueError, match="per physical spin"):
            r.neutron_intensity(q, form_factor={a: 1})


def test_grouped_real_space_and_interference(tmp_path):
    cell = glc.unit_cell([1])
    a, b = cell.add_site([0]), cell.add_site([.5])
    m = glc.model(cell, spin=.5)
    m.add_exchange(b, a, [1], 1.)
    m.add_exchange(a, b, [0], .1)
    c = glc.local_product(m, blocks=[[b, a.at([1])]], order=2)
    c.add_two_particle()
    p = glc.cartesian_moments()
    p["staggered"] = glc.moment([0,0,1], weights={a: 1, b: -1})
    c.add_dynamical_structure_factor(p)
    c.add_static_structure_factor(p)
    r = c.run()
    assert r.connected_correlation(("Mz", b), ("Mz", a), [1])[0] == pytest.approx(-.25)
    assert r.connected_correlation("Mz", "Mz")[0] == pytest.approx(.5)
    assert r.connected_correlations("Mz", "Mz")[1,0,0][0] == pytest.approx(-.25)
    q = [.7]
    staggered = {("Mz", a): 1, ("Mz", b): -1}
    assert r.variance(staggered, momentum=q).coefficients == pytest.approx(
        r.variance("staggered", momentum=q).coefficients)
    assert r.correlation_length_squared("Mz", momentum=[1]).coefficients[0] == pytest.approx(1/16)
    for method in (r.spectrum, r.pair_weight_series):
        row, = method([q], probes={"new": staggered, "old": "staggered"})
        for t in row["total_tensor_series"]:
            assert t[0][0] == pytest.approx(t[1][1])
            assert t[0][1] == pytest.approx(t[1][1])
    # Different site amplitudes must interfere before squaring.
    for sector in ("static", "one"):
        assert r.neutron_intensity([1], sector=sector)(0) == pytest.approx(1)
        assert r.neutron_intensity([2], sector=sector)(0) == pytest.approx(0)
        assert r.neutron_intensity([2], sector=sector, form_factor={a: 1, b: 2})(0) == pytest.approx(.25)
    path = tmp_path/"dimer.json"
    r.save(path)
    loaded = glc.Result.load(path)
    assert loaded.connected_correlations("Mz", "Mz") == r.connected_correlations("Mz", "Mz")
    assert loaded.variance({("Mz", 0): 1, ("Mz", 1): -1}).coefficients == pytest.approx(
        r.variance(staggered).coefficients)
    assert loaded.neutron_spectrum([q])[0]["groups"][0]["multiplicity"] == 3
    check_pairs(loaded)


def check_pairs(r):
    q = [.7]
    static = r.neutron_intensity(q)
    one = r.neutron_intensity(q, sector="one")
    two = r.neutron_intensity(q, sector="two")
    assert two.coefficients[2] > 0
    assert (one + two).coefficients == pytest.approx(static.coefficients, abs=1e-13)
    point, = r.neutron_spectrum([q], sector="two", cutoff=4, mesh=16, frequencies=[2,3], eta=.05)
    assert point["integrated_intensity"] > 0
    for x, y in zip(point["frequencies"], point["intensity"]):
        assert y == pytest.approx(sum(g["intensity"]*.05/pi/((g["energy"]-x)**2+.05**2)
                                      for g in point["groups"]))


def test_ordinary_spin_pair_weights():
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    m = glc.model(cell, spin=.5, field=[0,0,2])
    m.add_exchange(a, a, [1], [[.3,0,0], [0,0,0], [0,0,0]])
    c = glc.high_field(m, order=3)
    c.add_two_particle()
    c.add_static_structure_factor(glc.cartesian_spins())
    c.add_dynamical_structure_factor(glc.cartesian_spins())
    r = c.run()
    check_pairs(r)
    raw, = r.pair_bound_series([[0]], cutoff=3, mesh=16, probes={"density": "Sz"})
    assert raw["q"] == [0]


def test_matrix_site_cartesian_operators():
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    matrices = {"X": [[0,1],[1,0]], "Y": [[0,-1j],[1j,0]], "Z": [[1,0],[0,-1]]}
    m = glc.model(cell, sites={a: glc.local_space([[0,0],[0,1]], matrices)})
    c = glc.local_product(m, order=2)
    c.add_excitations()
    p = {name: glc.operator(a, name) for name in matrices}
    c.add_static_structure_factor(p)
    c.add_dynamical_structure_factor(p)
    r = c.run()
    lab = ("X", {"Y": 2}, "Z")
    with pytest.raises(ValueError, match="Cartesian"):
        r.neutron_intensity([1], per="cell")
    with pytest.raises(ValueError, match="physical spin"):
        r.neutron_intensity([1], components=lab)
    for sector in ("static", "one"):
        assert r.neutron_intensity([1], components=lab, per="cell", sector=sector)(1) == pytest.approx(4)
    assert r.neutron_spectrum([[1]], components=lab, per="cell")[0]["integrated_intensity"] == pytest.approx(4)
    with pytest.raises(ValueError, match="spin or moment"):
        r.correlation(("X", a), "Y")
