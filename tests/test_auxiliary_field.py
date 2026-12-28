"""Auxiliary longitudinal energies in the floating Ising site expansion."""
from fractions import Fraction

import pytest
import glc


z = [0, 0, 1]
origin = (0, 0, 0)
exchange = [[.8, 0, 0], [0, -.8, 0], [0, 0, .3]]


@pytest.mark.parametrize("spin", [.5, 1, 1.5, 3])
@pytest.mark.parametrize("t", [-.25, .75])
def test_polarized(spin, t):
    # g and mu_b act only on the actual Zeeman term. Hphys = -1.5 Sx.
    m = glc.model(field=[0, 0, 2], mu_b=.25)
    m.add_spin(spin, g=[[0, 0, 0], [0, 1, 0], [3, 0, 0]])
    for order in (0, 1, 4):
        c = glc.ising(m, axes=[[1, 0, 0]], order=order, auxiliary_field=t)
        energy = [-spin*(1.5+t), spin*t, 0, 0, 0][:order+1]
        gap = [1.5+t, -t, 0, 0, 0][:order+1]
        assert c.run().energy.coefficients == pytest.approx(energy)
        c.add_excitations()
        r = c.run()
        assert r.energy.coefficients == pytest.approx(energy)
        assert r.hopping[0, 0, origin] == pytest.approx(gap)
        assert r["auxiliary_field"] == [t] and r["physical_lambda"] == 1
        assert "Hdiag - A" in r["decomposition"] and "diagonal - A" in c.describe()
        c.add_observable("sx", glc.spin([1, 0, 0]))
        assert c.run().expectation("sx").coefficients == pytest.approx([spin] + [0]*order)


def dimer(field=1.25):
    m = glc.model(field=[0, 0, field])
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], exchange)
    return m, a, b


@pytest.mark.parametrize("limits", [{}, {"site_graphs": False},
                                    {"selection_rules": False, "compact_states": False}])
def test_dimer_closed_form_and_unequal_shift(limits):
    m, a, b = dimer()
    t = {b: Fraction(3, 4), a: .25}
    c = glc.ising(m, axes=[z, z], order=8, auxiliary_field=t, limits=limits)
    t[b] = 0
    c.add_excitations()
    assert c.request()["expansion"]["auxiliary_field"] == [.25, .75]
    r = c.run()
    # E0 = Jz/4 - sqrt((h + t_avg*(1-lambda))^2 + (.4 lambda)^2).
    # The two one-flip states do not hybridize. Expanding the square
    # directly also checks the odd powers from the diagonal perturbation.
    root = [1.75, -.5]
    for n in range(2, 9):
        square = .5**2 + .4**2 if n == 2 else 0
        root.append((square - sum(root[i]*root[n-i] for i in range(1, n)))/(2*root[0]))
    assert r.energy.coefficients == pytest.approx([(.3/4-root[0])/2]+[-v/2 for v in root[1:]])
    for i, shift in enumerate((.25, .75)):
        assert r.hopping[i, i, origin] == pytest.approx([1.25+shift-.15, -shift]+root[2:])
    assert not r["site_pair_creation_bound"] and not r["site_independent_set_bound"]


@pytest.mark.skipif(not glc.has_spglib, reason="spglib unavailable")
@pytest.mark.parametrize("action", [None, "spin_space"])
def test_symmetry_respects_counterterm_even_with_equal_h0(action):
    symmetry = True if action is None else dict(enabled=True, action=action)
    counts = []
    for strengths in (.5, [.25, .75]):
        m, a, b = dimer()
        if isinstance(strengths, list):
            for site, t in zip([a, b], strengths):
                m.set_field(site, [0, 0, 1.75-t])
        c = glc.ising(m, axes=[z, z], order=4, symmetry=symmetry, auxiliary_field=strengths)
        c.add_excitations()
        cfg = c.request()
        counts.append(glc.symmetry(cfg)["verified_operations"])
        r = c.run()
        plain = glc.run(cfg, symmetry=False)
        assert r.hopping == plain.hopping
        assert r.energy.coefficients == pytest.approx(plain.energy.coefficients)
    assert counts[0] > counts[1] >= 1


def test_distinct_counterterms_with_identical_reference_gaps():
    # The two components would collide if the vertex label encoded only H0.
    m = glc.model()
    for t in [.25, .75]:
        a, b = [m.add_spin(.5, field=[0, 0, 2-t]) for _ in range(2)]
        m.add_exchange(a, b, [0], exchange)
    c = glc.ising(m, axes=[z]*4, order=6, auxiliary_field=[.25, .25, .75, .75])
    c.add_excitations()
    c.add_observable("contrast", glc.spin(z, weights=[1, 0, -1, 0]))
    fast = c.run()
    slow = glc.run(dict(c.request(), limits=dict(site_graphs=False, kernel_cache_bytes=0)))
    assert fast.energy.coefficients == pytest.approx(slow.energy.coefficients)
    contrast = fast.expectation("contrast").coefficients
    assert contrast == pytest.approx(slow.expectation("contrast").coefficients)
    assert abs(contrast[3]) > 1e-6
    for i, t in enumerate([.25, .25, .75, .75]):
        assert fast.hopping[i, i, origin] == pytest.approx(slow.hopping[i, i, origin])
        assert fast.hopping[i, i, origin][1] == pytest.approx(-t)


def test_bounded_physical_spin_and_nonzero_transverse_field():
    m = glc.model(field=[.2, -.1, .4])
    a = m.add_spin(3)
    m.add_exchange(a, a, [1], [[.1, 0, 0], [0, -.1, 0], [0, 0, -.3]])
    c = glc.ising(m, axes=[z], order=4, auxiliary_field=.625)
    fast = c.run()
    full = glc.run(dict(c.request(), limits=dict(site_level_bound=False)))
    assert fast["site_level_bound"]["max_indexed_level"] < 6
    assert fast.energy.coefficients == pytest.approx(full.energy.coefficients)
    assert fast.energy.coefficients[1] == pytest.approx(3*.625)
    c.add_observable("mz", glc.spin(z))
    measured = c.run()
    assert measured["site_level_bound"] == fast["site_level_bound"]
    strict = glc.run(dict(c.request(), limits=dict(site_level_bound=True, require_site_certificate=True)))
    direct = glc.run(dict(c.request(), limits=dict(site_level_bound=False)))
    assert strict.expectation("mz").coefficients == measured.expectation("mz").coefficients
    assert direct.expectation("mz").coefficients == pytest.approx(measured.expectation("mz").coefficients)
    assert measured.energy.coefficients == pytest.approx(fast.energy.coefficients)
    assert measured.expectation("mz").coefficients[0] == pytest.approx(3)


def test_native_routes_and_zero():
    m, a, b = dimer()
    plain = glc.ising(m, axes=[z, z], order=4, algorithm="sites")
    plain.add_excitations()
    cfg = plain.request()
    for zero in [0, [0, 0], {a: 0, b: 0}]:
        c = glc.ising(m, axes=[z, z], order=4, algorithm="sites", auxiliary_field=zero)
        c.add_excitations()
        assert c.request() == cfg
    raw = plain.request()
    raw["expansion"]["auxiliary_field"] = [0, 0]
    r = glc.run(raw)
    assert r["site_pair_creation_bound"] and r.hopping == plain.run().hopping
    assert "auxiliary_field" not in r
    del raw["expansion"]["algorithm"]
    raw["expansion"]["auxiliary_field"] = .5
    r = glc.run(raw)
    assert r["algorithm"] == "sites" and r["auxiliary_field"] == [.5, .5]
    for patch in [dict(algorithm="clusters"), dict(algorithm="rectangles"),
                  dict(excitation_levels="all"), dict(two_particle=True),
                  dict(kind="high_field"), dict(kind="local_product")]:
        bad = dict(raw, expansion=dict(raw["expansion"], **patch))
        for fn in (glc.run, glc.symmetry):
            with pytest.raises(ValueError, match="auxiliary_field"):
                fn(bad)
    for section in ("static_response", "static_structure", "dynamics"):
        with pytest.raises(ValueError, match="auxiliary_field"):
            glc.run(dict(raw, **{section: {}}))
    with pytest.raises(ValueError, match="observables requires floating high_temperature"):
        glc.run(dict(raw, observables=[dict(name="mz", kind="spin", direction=z)]))
    with pytest.raises(ValueError, match="auxiliary_field"):
        glc.run(dict(cfg, auxiliary_field=1))


@pytest.mark.skipif(not glc.has_exact, reason="exact arithmetic unavailable")
def test_rational_zeros_and_guard():
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    c = glc.ising(m, order=4, axes=[z], arithmetic="rational", auxiliary_field=0)
    exact = c.run().energy.coefficients
    for t in [0, [0.], "0/3"]:
        cfg = c.request()
        cfg["expansion"]["auxiliary_field"] = t
        assert glc.run(cfg).energy.coefficients == exact
    for t in [1, [.25], "1e-300"]:
        cfg = c.request()
        cfg["expansion"]["auxiliary_field"] = t
        with pytest.raises(ValueError, match="auxiliary_field"):
            glc.run(cfg)
    with pytest.raises(ValueError, match="auxiliary_field"):
        glc.ising(m, order=4, axes=[z], arithmetic="rational", auxiliary_field=1)


@pytest.mark.parametrize("value", [True, "1", [0], [1, 2, 3], [True, 1], [[1], 0],
                                   float("inf"), float("nan")])
def test_invalid_field(value):
    m, _, _ = dimer()
    with pytest.raises(ValueError, match="auxiliary_field"):
        glc.ising(m, axes=[z, z], order=2, auxiliary_field=value)
    if isinstance(value, float):
        return
    cfg = glc.ising(m, axes=[z, z], order=2).request()
    cfg["expansion"]["auxiliary_field"] = value
    with pytest.raises(ValueError, match="auxiliary_field"):
        glc.run(cfg)


def test_dimer_magnetization_and_excitation_series():
    # For unequal shifts the pair of parallel states sees their mean.
    # The exact moment per spin is x/(2 sqrt(x^2 + (.4 lambda)^2)),
    # x = 1.75 - .5 lambda. Check its square without fitting any series.
    m, a, b = dimer()
    c = glc.ising(m, axes=[z, z], order=8, auxiliary_field={a: .25, b: .75})
    c.add_excitations()
    plain = c.run(threads=1)
    c.add_observable("mz", glc.spin(z))
    result = c.run(threads=1)
    assert result.energy.coefficients == pytest.approx(plain.energy.coefficients)
    assert result.hopping == plain.hopping
    moment = result.expectation("mz").coefficients
    assert moment[0] == .5 and moment[3] < 0
    squared = [sum(moment[i]*moment[n-i] for i in range(n+1)) for n in range(9)]
    x2 = [1.75**2, -1.75, .25] + [0]*6
    for n in range(9):
        lhs = sum(x2[i]*squared[n-i] for i in range(n+1))
        if n >= 2:
            lhs += .4**2 * squared[n-2]
        assert 4*lhs == pytest.approx(x2[n], abs=1e-13)


def neel_chain(field=0, jz=1, shift=.5, jxy=1, **options):
    cell = glc.unit_cell([1])
    a, b = cell.add_site([0]), cell.add_site([.5])
    m = glc.model(cell, spin=.5)
    m.set_field(a, [0, 0, field])
    m.set_field(b, [0, 0, -field])
    bonds = glc.neighbours(cell)
    m.add_exchange(bonds, [[jxy, 0, 0], [0, jxy, 0], [0, 0, jz]])
    return glc.ising(m, axes=[z, [0, 0, -1]], order=6, algorithm="sites",
                     auxiliary_field=shift, **options), bonds


def derivative(energy, step=1e-4):
    # Centered fourth-order difference of independent energy calculations.
    rows = [energy(i*step) for i in (-2, -1, 1, 2)]
    return [(a - 8*b + 8*c - d)/(12*step) for a, b, c, d in zip(*rows)]


def test_staggered_magnetization_at_fixed_shift():
    c, _ = neel_chain()
    energy = c.run(threads=1).energy.coefficients
    c.add_observable("staggered", glc.spin(z, weights=[1, -1]))
    result = c.run(threads=1)
    assert result.energy.coefficients == pytest.approx(energy)
    moment = result.expectation("staggered").coefficients
    assert moment[:4] == pytest.approx([.5, 0, -.125, -.125])
    assert result.expectation("staggered", per="cell").coefficients == pytest.approx(
        [2*v for v in moment])
    slope = derivative(lambda h: neel_chain(field=h)[0].run(threads=1).energy.coefficients)
    assert moment == pytest.approx([-v for v in slope], abs=2e-11, rel=1e-10)
    assert not result["site_pair_creation_bound"] and not result["site_independent_set_bound"]
    assert "site_level_bound" not in result
    cfg = c.request()
    del cfg["expansion"]["algorithm"]
    for limits in (dict(site_graphs=False), dict(compact_states=False),
                   dict(kernel_cache_bytes=0), dict(selection_rules=False)):
        control = glc.run(dict(cfg, limits=limits), threads=1)
        assert control["algorithm"] == "sites"
        assert control.energy.coefficients == pytest.approx(energy)
        assert control.expectation("staggered").coefficients == pytest.approx(moment)
    if glc.has_spglib:
        control = glc.run(cfg, symmetry=True, threads=1)
        assert glc.symmetry(cfg)["verified_operations"] >= 1
        assert control.expectation("staggered").coefficients == pytest.approx(moment)


def test_longitudinal_bond_insertion_and_zero_shift():
    c, bonds = neel_chain()
    zz = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
    c.add_observable("zz", glc.bond_operator(bonds, zz))
    slope = derivative(lambda j: neel_chain(jz=1+j)[0].run(threads=1).energy.coefficients)
    assert c.run(threads=1).expectation("zz").coefficients == pytest.approx(
        slope, abs=2e-11, rel=1e-10)
    for shift in (None, 0, [0, 0]):
        c, _ = neel_chain(shift=shift)
        c.add_observable("ms", glc.spin(z, weights=[1, -1]))
        assert "auxiliary_field" not in c.request()["expansion"]
        assert c.run(threads=1).expectation("ms").coefficients == pytest.approx(
            [.5, 0, -.5, 0, -.125, 0, -.03125])


def test_moment_rotated_by_g_and_distinct_local_axes():
    # A laboratory z field couples to S^z on A and S^x on B.
    def make(field):
        m = glc.model(field=[0, 0, field], mu_b=.5)
        a = m.add_spin(1, g=2)
        b = m.add_spin(.5, [.5], g=[[0, 0, 1], [0, 1, 0], [3, 0, 0]])
        m.add_exchange(a, b, [0], [[0, .12, .35], [-.08, .35, 0], [-.75, 0, 0]])
        return glc.ising(m, axes=[z, [1, 0, 0]], order=5, auxiliary_field=[.3, .7])

    c = make(.4)
    c.add_observable("mz", glc.moment(z))
    measured = c.run(threads=1)
    assert measured["compact_states"]
    result = measured.expectation("mz").coefficients
    assert result[0] == pytest.approx((1 + .75)/2)
    assert abs(result[2]) > 1e-6
    slope = derivative(lambda h: make(.4+h).run(threads=1).energy.coefficients)
    assert result == pytest.approx([-v for v in slope], abs=2e-11, rel=1e-10)
    # The same lab direction as a bare spin probe is transverse on B.
    bare = make(.4)
    bare.add_observable("sz", glc.spin(z))
    mixed = bare.run(threads=1)
    assert not mixed["compact_states"]
    assert mixed.expectation("sz").coefficients[0] == pytest.approx(.5)
    full = glc.run(dict(bare.request(), limits=dict(site_graphs=False)), threads=1)
    assert mixed.expectation("sz").coefficients == pytest.approx(full.expectation("sz").coefficients)


@pytest.mark.parametrize("spin", [.5, 1, 1.5, 2])
def test_transverse_spin_in_shifted_field(spin):
    def make(hy):
        m = glc.model(field=[.3, hy, 2])
        m.add_spin(spin)
        return glc.ising(m, axes=[z], order=6, auxiliary_field=.5)

    c = make(.4)
    c.add_observable("sy", glc.spin([0, 1, 0]))
    r = c.run(threads=1)
    moment = r.expectation("sy").coefficients
    # The physical transverse field enters V, so -dE/dhy = lambda <Sy>.
    slope = derivative(lambda h: make(.4+h).run(threads=1).energy.coefficients)
    assert slope == pytest.approx([0] + [-v for v in moment[:-1]], abs=2e-11, rel=1e-10)
    # Exact direction of the resultant field through the highest power.
    assert moment == pytest.approx([spin*x for x in (0, .16, .032, .0032, -.00064, -.000416,
                                                     -.0001088)])
    assert not r["compact_states"]


def test_transverse_bond_and_shifted_support():
    c, bonds = neel_chain()
    xy = [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
    c.add_observable("xy", glc.bond_operator(bonds, xy))
    r = c.run(threads=1)
    actual = r.expectation("xy").coefficients
    assert actual[:4] == pytest.approx([0, -.25, -.125, 1/96])
    # An interaction derivative needs one more energy coefficient.
    slope = derivative(lambda j: neel_chain(jxy=1+j)[0].run(threads=1).energy.coefficients)
    assert slope[1:] == pytest.approx(actual[:-1], abs=2e-11, rel=1e-10)
    assert not r["compact_states"]
    for limits in (dict(compact_states=False), dict(site_graphs=False),
                   dict(kernel_cache_bytes=0, selection_rules=False)):
        ctrl = glc.run(dict(c.request(), limits=limits), threads=1)
        assert ctrl.expectation("xy").coefficients == pytest.approx(actual)
    if glc.has_spglib:
        assert glc.symmetry(c.request())["verified_operations"] >= 1
        sym = glc.run(c.request(), symmetry=True, threads=1)
        assert sym.expectation("xy").coefficients == pytest.approx(actual)
    with pytest.raises(ValueError, match="require_site_certificate needs a diagonal observable"):
        glc.run(dict(c.request(), limits=dict(require_site_certificate=True)))


def test_shifted_observable_guards():
    c, _ = neel_chain(limits={"site_level_bound": True})
    c.add_observable("moment", glc.spin(z))
    with pytest.raises(ValueError, match="site_level_bound"):
        c.request()
    raw = neel_chain()[0].request()
    raw.update(observable=dict(kind="spin", direction=z), limits=dict(site_level_bound=True))
    with pytest.raises(ValueError, match="site_level_bound"):
        glc.run(raw)
