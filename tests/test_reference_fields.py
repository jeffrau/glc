"""Independent spin reference fields, including onsite perturbations of spin halves."""
import json
import os
from pathlib import Path
import runpy
import subprocess

import pytest
import glc


example = Path(__file__).resolve().parents[1] / "examples/python/reference_fields.py"
honeycomb = runpy.run_path(str(example))["calculation"]
z = [0, 0, 1]


def test_site_order_snapshot_and_default():
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(1, [.5])
    m.add_exchange(a, b, [0], [[.2, .1, 0], [0, .3, -.1], [.1, 0, .5]])
    fields = [[0, 1, 0], [1, 0, 0]]
    for site, field in zip([a, b], fields):
        m.set_field(site, field)
    default = glc.high_field(m, order=3)
    calc = glc.high_field(m, order=3, reference_fields={b: fields[1], a: fields[0]})
    assert "reference_fields" not in default.request()["expansion"]
    assert calc.request() == glc.high_field(m, order=3, reference_fields=fields).request()
    fields[0][1] = 4
    m.set_field(a, z)
    assert calc.request()["expansion"]["reference_fields"][0] == [0, 1, 0]
    assert calc.request()["model"] == default.request()["model"]
    for c in [default, calc]:
        c.add_two_particle(momenta=[])
        c.add_dynamical_structure_factor({"sz": glc.spin(z)})
    s, t = default.run(), calc.run()
    assert s.energy.coefficients == pytest.approx(t.energy.coefficients)
    assert s.hopping == t.hopping
    assert s.two_particle.interaction == t.two_particle.interaction
    assert s.two_particle.transitions == t.two_particle.transitions


@pytest.mark.parametrize("spin", [.5, 1, 1.5])
@pytest.mark.parametrize("pair", [False, True])
def test_transverse_physical_field(spin, pair):
    # H = lambda I - 4 (1-lambda) Sz - 3 lambda Sx. The exact gap is
    # sqrt(16 (1-lambda)^2 + 9 lambda^2), including the onsite subtraction.
    d = int(2*spin + 1)
    m = glc.model(field=[0, 0, -1], mu_b=.5)
    m.add_spin(spin, field=z, g=[[1, 0, 0], [0, 1, 0], [6, 0, 0]],
               onsite=[[int(i == j) for j in range(d)] for i in range(d)])
    c = glc.high_field(m, order=3, reference_fields=[[0, 0, 4]])
    c.add_observable("mz", glc.moment(z))
    c.add_static_response(glc.spin([1, 0, 0]))
    if pair:
        c.add_two_particle(momenta=[])
    else:
        c.add_excitations(momenta=[])
    r = c.run()
    assert r.energy.coefficients == pytest.approx([-4*spin, 1+4*spin, -9*spin/8, -9*spin/8])
    assert r.hopping[0, 0, (0, 0, 0)] == pytest.approx([4, -4, 9/8, 9/8])
    assert r.expectation("mz").coefficients[:3] == pytest.approx([0, 9*spin/4, 9*spin/4])
    assert r.series("susceptibility_per_site").coefficients[:2] == pytest.approx([spin/4]*2)
    if pair:
        frame, = r.two_particle.particle_grading
        assert frame["axis"] == pytest.approx(z)
        assert frame["gaps"] == pytest.approx([4*i for i in range(d)])


def matrix_reference():
    # Independent local_product representation in a fixed laboratory basis.
    cell = glc.unit_cell([1, 0], [.5, 3**.5/2], coordinates="fractional")
    a, b = cell.add_site([0, 0]), cell.add_site([1/3, 1/3])
    sz = [[.5, 0], [0, -.5]]
    ops = dict(sx=[[0, .5], [.5, 0]], sy=[[0, -.5j], [.5j, 0]], sz=sz)

    def site(h):
        return glc.local_space([[-h/2, 0], [0, h/2]], ops, v=[[h/2, 0], [0, -h/2]],
                               physical_spins=1)

    m = glc.model(cell, sites={a: site(1.8), b: site(-1.8)})
    for shift in ([0, 0], [-1, 0], [0, -1]):
        for name, coupling in zip(ops, [.9, .9, 1.2]):
            m.add_product(a, name, b, name, shift, coupling)
    c = glc.local_product(m, order=4)
    c.add_two_particle(momenta=[])
    c.add_dynamical_structure_factor({"sz": glc.onsite([sz, sz])})
    return c.run()


def compare_table(a, b):
    for key in a.keys() | b.keys():
        assert a.get(key, (0,)*5) == pytest.approx(b.get(key, (0,)*5), abs=1e-13)


def test_honeycomb_pair_response(tmp_path):
    c = honeycomb()
    r, other = c.run(), matrix_reference()
    assert r.energy.coefficients == pytest.approx(other.energy.coefficients)
    assert r.energy.coefficients[:3] == pytest.approx([-.9, .45, -.084375])
    compare_table(r.hopping, other.hopping)
    compare_table(r.two_particle.interaction, other.two_particle.interaction)
    compare_table(r.two_particle.transitions[0], other.two_particle.transitions[0])
    q = [[.5, 0]]
    wt = r.pair_weight_series([[0, 0], *q])
    assert all(abs(t[0][0][0]) < 1e-14 for t in wt[0]["total_tensor_series"])
    assert wt[1]["total_tensor_series"][2][0][0][0] == pytest.approx(5/128)
    r.save(tmp_path / "saved.json")
    saved = glc.Result.load(tmp_path / "saved.json")
    assert saved["input"]["expansion"]["reference_fields"] == [[0, 0, 1.8], [0, 0, -1.8]]
    poles = saved.pair_bound_series(q, cutoff=4, mesh=12)[0]["shells"][0]["poles"]
    assert len(poles) == 3
    assert sum(p["tensor"][2][0][0][0] for p in poles) == pytest.approx(5/128)
    for p in poles:
        assert p["energy"][:2] == pytest.approx([3.6, -1.2])
    grid = dict(cutoff=4, mesh=12, frequencies=[2, 2.5, 3, 3.5, 4], eta=.1)

    def spectrum(result):
        point = result.pair_spectrum(q, **grid)[0]
        assert point["response"]["sum_rule_residual"] < 1e-12
        return [t[0][0][0] for t in point["response"]["structure_factor"]]
    assert spectrum(saved) == pytest.approx(spectrum(other), abs=1e-12)


def test_independent_passes_and_symmetry():
    c = honeycomb()
    c.add_observable("ms", glc.spin(z, weights=[1, -1]))
    cfg = c.request()
    cfg["limits"] = dict(reuse_response=False, reference_observable_identity=False)
    slow = glc.run(cfg)
    cfg = c.request()
    if glc.has_spglib:
        cfg["symmetry"] = dict(enabled=True, action="spin_space")
        assert glc.symmetry(cfg)["verified_operations"] > 1
    fast = glc.run(cfg, threads=2 if glc.has_openmp else 1)
    assert fast["observable_from_reference_energy"]
    assert not slow["observable_from_reference_energy"]
    assert fast.expectation("ms").coefficients == pytest.approx(slow.expectation("ms").coefficients)
    compare_table(fast.hopping, slow.hopping)
    compare_table(fast.two_particle.interaction, slow.two_particle.interaction)
    compare_table(fast.two_particle.transitions[0], slow.two_particle.transitions[0])


def test_automatic_pair_cutoff(tmp_path):
    result = honeycomb().run()
    q = [[.5, 0]]
    fixed, = result.pair_bound_series(q, cutoff=3, fixed_cutoff=True)
    assert fixed["cutoff_history"] == [3] and not fixed["cutoff_limited"]
    assert {p["reason"] for p in fixed["shells"][0]["rejected"]} == {"exterior_residual"}
    assert not fixed["shells"][0]["poles"]
    grown, = result.pair_bound_series(q, cutoff=3)
    assert grown["cutoff_history"] == [3, 4]
    assert not grown["cutoff_limited"] and not grown["shells"][0]["rejected"]
    automatic, = result.pair_bound_series(q)
    larger, = result.pair_bound_series(q, cutoff=5, fixed_cutoff=True)
    for point in (automatic, grown):
        assert len(point["shells"][0]["poles"]) == 3
        for p, ref in zip(point["shells"][0]["poles"], larger["shells"][0]["poles"]):
            assert p["energy"] == pytest.approx(ref["energy"])
            assert [t[0][0][0] for t in p["tensor"]] == pytest.approx(
                [t[0][0][0] for t in ref["tensor"]])
    # Two hard-core flavors in two dimensions. R=3 needs 97 rows, R=4 needs 161.
    limited, = result.pair_bound_series(q, cutoff=3, max_dimension=160)
    assert limited["cutoff_limited"] and limited["shells"] == fixed["shells"]
    assert result.pair_bound_series(q, cutoff=3, max_dimension=161) == [grown]
    with pytest.raises(ValueError, match="max_dimension"):
        result.pair_bound_series(q, max_dimension=1)
    with pytest.raises(ValueError, match="cutoff"):
        result.pair_bound_series(q, fixed_cutoff=True)
    with pytest.raises(ValueError, match="cutoff"):
        result.pair_bound_series(q, cutoff=0)
    with pytest.raises(ValueError, match="support"):
        result.pair_bound_series(q, cutoff=1, fixed_cutoff=True)
    assert result.pair_bound_series(q, cutoff=1)[0]["shells"] == grown["shells"]
    if binary := os.environ.get("GLC_TEST_BINARY"):
        path = tmp_path / "pair.json"
        result.save(path)
        cmd = [binary, "pair-bound-series", path, "--momenta", json.dumps(q)]
        for flags, expected in [([], automatic), (["--cutoff", "3"], grown),
                                (["--cutoff", "3", "--fixed-cutoff"], fixed)]:
            assert json.loads(subprocess.check_output(cmd + flags)) == [expected]


def reference_chain(spins, order=4, **options):
    m = glc.model(field=[.1, -.3, .4], mu_b=.7)
    a = m.add_spin(spins[0], g=[[2, .1, .3], [.2, .8, 0], [0, -.1, 1]])
    b = m.add_spin(spins[1], [.5], field=[.4, -.1, .3],
                   g=[[1, 0, .2], [0, 1.5, 0], [.1, .3, 2]])
    m.add_exchange(a, b, [0], [[.23, .04, -.13], [-.06, .1, .01], [.1, -.17, .3]])
    m.add_exchange(b, a, [1], [[-.07, .02, .19], [-.04, .11, .09], [-.21, .05, .15]])
    return glc.high_field(m, order=order, reference_fields={b: [.4, .9, -.5], a: [-.2, -.3, .8]},
                          **options)


@pytest.mark.parametrize("spins", [(.5, .5), (1, .5), (.5, 1), (1, 1)])
def test_reference_site_supports(spins):
    r = reference_chain(spins).run()
    assert r["algorithm"] == "sites" and r["compact_states"]
    expected = reference_chain(spins, algorithm="clusters").run()
    assert expected["algorithm"] == "clusters"
    assert r.energy.coefficients == pytest.approx(expected.energy.coefficients, abs=1e-13, rel=1e-12)
    for l in (dict(site_graphs=False), dict(kernel_cache_bytes=0), dict(compact_states=False)):
        other = reference_chain(spins, algorithm="sites", limits=l).run()
        assert other.energy.coefficients == pytest.approx(r.energy.coefficients, abs=1e-13, rel=1e-12)


def test_reference_site_mixed_spin_frames():
    for n in (4, 5):
        c = reference_chain((1.5, 2), n)
        r = c.run(threads=2 if glc.has_openmp else 1)
        assert r["site_level_bound"]["max_indexed_level"] == [2, 2]
        assert r["site_level_bound"]["physical_twice_spin"] == [3, 4]
        control = reference_chain((1.5, 2), n, limits=dict(site_level_bound=False)).run()
        assert "site_level_bound" not in control
        assert r.energy.coefficients == pytest.approx(control.energy.coefficients, abs=1e-12, rel=1e-12)
        if glc.has_spglib:
            sym = dict(enabled=True, action="spin_space", antiunitary=True)
            c = reference_chain((1.5, 2), n, symmetry=sym)
            assert glc.symmetry(c.request())["operations"]
            assert c.run().energy.coefficients == pytest.approx(r.energy.coefficients)
    # Check a case whose unbounded directed bond matrices would be enormous.
    r = reference_chain((25, 50), limits=dict(max_states=3**4)).run()
    assert r["site_level_bound"]["max_indexed_level"] == [2, 2]
    assert r["largest_cluster_states"] <= 3**4
    assert r["reference_screening"]["full_diagonal_clusters"] == 0
    with pytest.raises(RuntimeError, match="max_states"):
        reference_chain((25, 50), limits=dict(max_states=2)).run()


@pytest.mark.parametrize("spin", [50, 50.5, 100])
def test_reference_level_bound_transverse_field(spin):
    # The model's global field is overridden. With mu_b and g the physical
    # field is (1,0,2). E(lambda) = -S sqrt(4 + lambda^2).
    m = glc.model(field=[0, 0, -4], mu_b=.5)
    m.add_spin(spin, field=[1, 0, 1], g=[[2, 0, 0], [0, 1, 0], [0, 0, 4]])
    c = glc.high_field(m, reference_fields=[[0, 0, 2]], order=8, limits=dict(max_states=5))
    r = c.run()
    assert r["largest_cluster_states"] == 5
    assert r["site_level_bound"]["max_indexed_level"] == 4
    assert r.energy.coefficients == pytest.approx(
        [-2*spin, 0, -spin/4, 0, spin/64, 0, -spin/512, 0, 5*spin/16384])
    if spin <= 50:
        assert glc.high_field(m, order=1).run()["algorithm"] == "clusters"
    else:
        with pytest.raises(ValueError, match="compact site"):
            glc.high_field(m, order=1).run()
        for option in ("site_level_bound", "site_graphs", "compact_states", "reference_certificate"):
            with pytest.raises(ValueError, match="compact site"):
                glc.high_field(m, reference_fields=[z], order=2, limits={option: False}).run()


def test_large_spin_matrices_scale_with_order():
    m = glc.model(field=[1, 0, 2])
    m.add_spin(1_000_000)
    r = glc.high_field(m, order=2, reference_fields=[[0, 0, 2]], limits=dict(max_states=2)).run()
    assert r["largest_cluster_states"] == 2
    assert r.energy.coefficients == pytest.approx([-2_000_000, 0, -250_000])


def test_reference_higher_rank_onsite_and_scalar():
    m = glc.model()
    m.add_spin(1, onsite=[[3, 0, .5], [0, 4, 0], [.5, 0, 5]])
    r = glc.high_field(m, order=6, reference_fields=[z]).run()
    assert "site_level_bound" not in r
    # 4 lambda - sqrt(1 + lambda^2/4)
    assert r.energy.coefficients == pytest.approx([-1, 4, -1/8, 0, 1/128, 0, -1/1024])
    with pytest.raises(ValueError, match="site_level_bound"):
        glc.high_field(m, order=2, reference_fields=[z], limits=dict(
            site_level_bound=True, require_site_certificate=True)).run()


def test_reference_diagonal_bond_and_counterterm_colors():
    # The two dimers have identical transverse exchanges and H0. The difference
    # between longitudinal exchanges must survive graph reuse and centering.
    m = glc.model()
    for j in (.3, -.4):
        a, b = m.add_spin(.5), m.add_spin(.5)
        m.add_exchange(a, b, [0], [[.7, 0, .1], [0, .3, 0], [0, -.1, j]])
    fields = [z] * 4
    for n in (0, 1, 2, 6):
        c = glc.high_field(m, order=n, reference_fields=fields)
        r = c.run()
        control = glc.high_field(m, order=n, reference_fields=fields, algorithm="clusters").run()
        assert r.energy.coefficients == pytest.approx(control.energy.coefficients, abs=1e-13, rel=1e-12)
        if n:
            assert r.energy.coefficients[1] == pytest.approx(.5 + (.3-.4)/16)


def test_reference_zero_physical_onsite_reexpansion():
    # Independent all-order identity for zero physical onsite terms, tested
    # on a frustrated triangular lattice with oriented, mixed exchanges.
    m = glc.model(glc.unit_cell([1, 0], [.5, 3**.5/2]))
    a = m.add_spin(.5, [0, 0])
    for delta in [[1, 0], [0, 1], [1, -1]]:
        m.add_exchange(a, a, delta, [[.2,.1,.04], [-.1,.13,.2], [0,.05,.3]])
    h = [.3, -.2, .8]
    c = glc.high_field(m, order=5, reference_fields=[h])
    actual = c.run()
    m.field = h
    bare = glc.high_field(m, order=5).run().energy
    x = glc.Series([0, 1, 0, 0, 0, 0])
    control = (1-x)*bare.compose(x/(1-x))
    assert actual.energy.coefficients == pytest.approx(control.coefficients, abs=2e-13, rel=1e-12)


def test_reference_only_energy_switches_automatically():
    calc = reference_chain((.5, .5), 2)
    calc.add_observable("mz", glc.spin(z))
    assert calc.run()["algorithm"] == "clusters"
    cfg = calc.request()
    cfg["expansion"]["algorithm"] = "sites"
    with pytest.raises(ValueError, match="reference_fields"):
        glc.run(cfg)
    with pytest.raises(ValueError, match="reference_fields"):
        glc.symmetry(cfg)


def test_invalid_reference_fields():
    m = glc.model()
    a = m.add_spin(.5)
    m.add_spin(.5, [.5])
    for bad in ([], [z], {a: z}, [z, [0, 0]], [z, [0, 0, 0]], [z, [0, 0, True]],
                [z, [0, 1j, 0]], [z, [0, 0, float("nan")]]):
        with pytest.raises(ValueError):
            glc.high_field(m, order=1, reference_fields=bad)
    for change in (dict(kind="ising"), dict(kind="high_temperature"), dict(algorithm="sites"),
                   dict(reference_axes=[z, z]), dict(arithmetic="rational"),
                   dict(reference_fields=[z]), dict(reference_fields=[z, [0, 0, 0]]),
                   dict(reference_fields=[z, [0, 1, False]]), dict(reference_field=z)):
        cfg = honeycomb(1).request()
        cfg["expansion"].update(change)
        for fn in (glc.run, glc.symmetry):
            with pytest.raises(ValueError, match="reference_fields"):
                fn(cfg)
    cfg = honeycomb(1).request()
    cfg["model"]["reference_fields"] = cfg["expansion"].pop("reference_fields")
    with pytest.raises(ValueError, match="reference_fields"):
        glc.run(cfg)


@pytest.mark.skipif("GLC_TEST_BINARY" not in os.environ, reason="CLI unavailable")
def test_cli(tmp_path):
    c = honeycomb(2)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(glc.native_input(c.request())))
    raw = subprocess.check_output([os.environ["GLC_TEST_BINARY"], "run", path])
    data = json.loads(raw)
    assert data["two_particle"]["interaction"] == c.run()["two_particle"]["interaction"]
