"""Public builders, independent reference Hamiltonians and physical coordinate checks."""
from fractions import Fraction
from math import sqrt
import json

import pytest
import glc


z = [0, 0, 1]
x = [1, 0, 0]


def chain(ja=1, jb=0.25):
    cell = glc.unit_cell([1])
    a, b = cell.add_site([0]), cell.add_site([0.5])
    m = glc.model(cell, spin=0.5)
    strong = m.add_exchange(a, b, [0], ja)
    weak = m.add_exchange(b, a, [1], jb)
    return m, a, b, strong, weak


@pytest.mark.parametrize("backend", ["spin", "local"])
def test_observable_mapping_matches_individual_sources(backend):
    from types import MappingProxyType

    m, *_ = chain()
    sources = {"mz": glc.moment(z), "ls": glc.spin(z, weights=[1, -1])}
    batch, single = (glc.high_temperature(m, order=3, backend=backend) for _ in range(2))
    batch.add_observable(MappingProxyType(sources))
    for name, op in sources.items():
        single.add_observable(name=name, op=op)
    sources.clear()
    for calc in (batch, single):
        calc.add_covariances()
    assert batch.request() == single.request()
    result = batch.run(threads=1)
    assert result.observable_names == ("mz", "ls")
    assert result["static_structure"]["channels"] == ["mz", "ls"]
    assert result.susceptibility("mz", "ls").order == 2
    assert result.covariance("mz", "ls").order == 3


def test_observable_batch_validation_leaves_request_intact():
    m, *_ = chain()
    calc = glc.high_temperature(m, order=3)
    op = glc.spin(z)
    calc.add_observable("first", op)
    before = calc.request()
    for bad, error in [({}, ValueError), ({"next": op, " ": op}, ValueError),
                       ({"next": op, "first": op}, ValueError),
                       ({"next": op, "bad": None}, TypeError),
                       (glc.magnetic_moments(), TypeError)]:
        with pytest.raises(error):
            calc.add_observable(bad)
        assert calc.request() == before
    calc.add_observable({"next": op})
    assert [x["name"] for x in calc.request()["observables"]] == ["first", "next"]

    for calc in (glc.high_temperature(m, order=3, arithmetic="rational"),
                 glc.ising(m, axes=[z, x], order=2)):
        with pytest.raises(ValueError, match="only one"):
            calc.add_observable({"a": op, "b": op})
        calc.add_observable({"a": op})
        assert calc.request()["observable"]["name"] == "a"
        with pytest.raises(ValueError, match="only one"):
            calc.add_observable({"b": op})


def test_cells_shells_and_orientations():
    cell = glc.unit_cell([1, 1], [1, -1])
    a = cell.add_site([0, 0])
    b = cell.add_site([1, 0])
    assert b.position == (.5, .5, 0)
    nn = glc.neighbours(cell)
    assert len(nn) == len(glc.neighbours(cell, 2)) == 4
    assert all(t.a == a and t.b == b and t.length == 1 for t in nn)
    assert nn == glc.neighbours(cell)
    assert nn[0].reversed().reversed() == nn[0]
    assert tuple(t.key for t in nn) == tuple(sorted(t.key for t in nn))
    skew = glc.unit_cell([1, 0], [27, .25])
    skew.add_site([0])
    first, = glc.neighbours(skew)
    assert first.shift == (-27, 1, 0)
    assert first.length == .25
    unwrapped = glc.unit_cell([1])
    unwrapped.add_site([53.5])
    unwrapped.add_site([-10])
    assert {b.shift[0] for b in glc.neighbours(unwrapped)} == {63, 64}


@pytest.mark.skipif(not glc.has_spglib, reason="requires spglib")
def test_spatial_shell_classes():
    h = sqrt(3)/2
    layer = glc.unit_cell([2.5, h], [.5, 3*h])
    for u, v in [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (0, 2)]:
        layer.add_site([u+v/2, v*h])
    assert sorted(len(o.members) for o in glc.neighbour_classes(layer)) == [3, 6, 6]
    pyro = glc.unit_cell([0, .5, .5], [.5, 0, .5], [.5, .5, 0], coordinates="fractional")
    for a in [[0, 0, 0], [.5, 0, 0], [0, .5, 0], [0, 0, .5]]:
        pyro.add_site(a)
    groups = glc.neighbour_classes(pyro, shell=3)
    assert [len(o.members) for o in groups] == [12, 12]
    assert {b for o in groups for b in o.members} == set(glc.neighbours(pyro, 3))
    assert all(o.representative == o.members[0] for o in groups)


def test_dispatch_and_snapshot():
    c = glc.unit_cell([1])
    a = c.add_site([0])
    m = glc.model(c, spin=1)
    link = c.bond(a, a, [1])
    for invalid in [True, [1, 2, 3], [[1, 0], [0, 1]]]:
        with pytest.raises(ValueError):
            m.add_exchange(link, invalid)
    with pytest.raises(ValueError):
        m.add_exchange([link, link.reversed()], 2)
    j = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    term, = m.add_exchange((t for t in [link]), j=j)
    calc = glc.high_temperature(m, order=3)
    calc.add_observable("reverse", glc.bond_operator(link.reversed(), j))
    j[0][1] = 42
    m.set_field(a, [1, 0, 0])
    m.add_exchange(a, a, [2], j=0)
    cfg = calc.request()
    assert cfg["observable"]["tensor"] == [[1, 4, 7], [2, 5, 8], [3, 6, 9]]
    assert len(cfg["model"]["bonds"]) == 1 and "field" not in cfg["model"]["sites"][0]
    cfg["model"]["bonds"].clear()
    assert len(calc.request()["model"]["bonds"]) == 1
    with pytest.raises(ValueError):
        m.add_exchange(term.bond.reversed(), 2)
    foreign = glc.model(c, spin=1)
    with pytest.raises(ValueError):
        glc.high_temperature(foreign, order=2).add_observable("a", glc.bond_energy(term))


def test_bond_tensors_in_supplied_order():
    m, a, b, rung, weak = chain()
    # A reversed intercell bond followed by an intracell bond. The first
    # tensor is deliberately nonsymmetric to detect missed transposes.
    j = [[0, 2, 0], [0, 0, 0], [0, 0, 1]]
    minus_zz = [[0, 0, 0], [0, 0, 0], [0, 0, -1]]
    links = [weak.bond.reversed(), rung.bond]
    op = glc.bond_operator(iter(links), tensors=iter([j, minus_zz]))
    j[0][1] = 99
    calc = glc.high_temperature(m, order=3)
    calc.add_observable("order", op)
    native = calc.request()
    jt = [[0, 0, 0], [2, 0, 0], [0, 0, 1]]
    assert native["observable"] == dict(kind="bond", name="order", bond_indices=[1, 0],
                                        tensors=[jt, minus_zz])
    result = calc.run()
    assert result.expectation("order", per="cell").coefficients[1] == pytest.approx(3/64)
    local = glc.high_temperature(m, order=3, backend="local")
    local.add_observable("order", op)
    other = local.run()
    for method in ("expectation", "susceptibility"):
        assert getattr(result, method)("order").coefficients == pytest.approx(
            getattr(other, method)("order").coefficients)

    m.field = [0, 0, 2]
    static = glc.high_field(m, order=2)
    static.add_static_response(op, wavevector=[.5])
    source = static.request()["static_response"]["A"]
    assert source["tensors"] == [[[-x for x in row] for row in jt], minus_zz]


@pytest.mark.parametrize("translated", [False, True])
def test_grouped_bond_tensors_match_oriented_products(translated):
    m, a, b, rung, weak = chain()
    group = [b, a.at([1])] if translated else [a, b]
    rev = weak.bond.reversed()
    op = glc.bond_operator([rev, rung.bond], tensors=[
        [[0, 2, 0], [0, 0, 0], [0, 0, 1]], [[0, 0, 0], [0, 0, 0], [0, 0, -1]]])
    explicit = glc.components([glc.product(rev, "sx", "sy", 2), glc.product(rev, "sz", "sz"),
                               glc.product(rung.bond, "sz", "sz", -1)])

    def run(probe):
        calc = glc.local_product(m, order=3, blocks=[group])
        calc.add_observable("q", probe)
        calc.add_static_response(probe, wavevector=[.5])
        return calc.run()

    result, control = run(op), run(explicit)
    assert result.expectation("q").coefficients == pytest.approx(control.expectation("q").coefficients)
    assert result.series("susceptibility_per_cell").coefficients == pytest.approx(
        control.series("susceptibility_per_cell").coefficients)


def test_bond_tensors_shared_and_scalar():
    m, _, _, rung, weak = chain(1, 1)
    links = [rung.bond, weak.bond]

    def request(probe):
        calc = glc.high_temperature(m, order=2)
        calc.add_observable("q", probe)
        return calc.request()["observable"]

    assert request(glc.bond_operator(links, tensors=[2, 2])) == request(
        glc.bond_operator(links, tensor=2)) == request(glc.bond_operator(links, 2))
    assert request(glc.bond_operator(links[0], tensors=[1])) == request(glc.bond_operator(links[0], 1))
    assert request(glc.bond_operator(links, tensors=[0, -2]))["tensors"] == [
        [[0]*3]*3, [[-2, 0, 0], [0, -2, 0], [0, 0, -2]]]
    exact = glc.high_temperature(m, order=2, arithmetic="rational")
    with pytest.raises(ValueError, match="shared diagonal"):
        exact.add_observable("q", glc.bond_operator(links, tensors=[1, -1]))
    exact.add_observable("q", glc.bond_operator(links, tensors=[1, 1]))
    assert "tensor" in exact.request()["observable"]


def test_bond_tensors_validation():
    m, a, b, rung, weak = chain()
    links = [rung.bond, weak.bond]
    with pytest.raises(ValueError, match="exactly one"):
        glc.bond_operator(links)
    with pytest.raises(ValueError, match="exactly one"):
        glc.bond_operator(links, 0, tensors=[1, -1])
    for bad in ([], [1], [1, 2, 3], 5, "12", {1, 2}, {0: 1, 1: 2}, [True, 1],
                [1, [1, 2, 3]], [1, float("nan")], [1, 1j]):
        with pytest.raises(ValueError):
            glc.bond_operator(links, tensors=bad)
    with pytest.raises(ValueError, match="ordered"):
        glc.bond_operator(set(links), tensors=[1, 2])
    with pytest.raises(ValueError, match="duplicate probe bond"):
        glc.high_temperature(m, order=2).add_observable(
            "q", glc.bond_operator([rung.bond, rung.bond.reversed()], tensors=[1, 2]))
    with pytest.raises(ValueError, match="requires an exchange"):
        glc.high_temperature(m, order=2).add_observable(
            "q", glc.bond_operator(m.cell.bond(a, b, [2]), tensors=[1]))


def test_supercell_plaquette():
    c = glc.unit_cell([1, 0], [0, 1])
    a = c.add_site([0, 0])
    m = glc.model(c, spin=.5)
    m.add_exchange(glc.neighbours(c), 1)
    m.add_exchange(glc.neighbours(c, 2), .2)
    large, image = glc.supercell(m, [2, 2])
    corners = [image(a, p) for p in ([0, 0], [1, 0], [1, 1], [0, 1])]
    explicit = glc.model(large.cell, spin=.5)
    perimeter = []
    for bond in glc.neighbours(large.cell):
        t = explicit.add_exchange(bond, 1)
        if not any(bond.shift):
            perimeter.append(t)
    explicit.add_exchange(glc.neighbours(large.cell, 2), .2)
    full = glc.local_product(large, blocks=[corners], order=2)
    alt = glc.local_product(explicit, blocks=[corners], strong=perimeter, order=2)
    assert len(full.request()["model"]["bonds"]) == 10
    assert len(alt.request()["model"]["sites"][0]["weak_bonds"]) == 2
    assert full.run().energy_per_cell.coefficients[:2] == pytest.approx([-1.9, 0])
    assert alt.run().energy_per_cell.coefficients[:2] == pytest.approx([-2, .1])


def test_translated_block_and_archive(tmp_path):
    m, a, b, _, _ = chain(.25, 1)
    calc = glc.local_product(m, blocks=[[b, a.at([1])]], order=3)
    calc.add_static_structure_factor({"z": glc.spin(z)})
    calc.add_static_response(glc.spin(z), wavevector=[.5])
    calc.add_observable("original", glc.spin(z, weights={a: 2, b: 3}))
    req = calc.request()
    assert req["static_response"]["A"]["weights"] == [1, -1]
    assert req["observable"]["weights"] == [3, 2]
    assert req["model"]["bonds"][0]["delta"] == [1, 0, 0]
    assert "dimension 4" in calc.describe()
    r = calc.run()
    assert r.series("susceptibility_per_cell").coefficients[0] == pytest.approx(2)
    assert r.energy.coefficients[0] == pytest.approx(-.375)
    result = r.physical_correlation("z", b, a, [1])
    assert result[0] == pytest.approx(-.25)
    assert r.physical_correlation("z", b, a)[0] == pytest.approx(0)
    path = tmp_path / "grouped.json"
    r.save(path)
    saved = glc.Result.load(path)
    assert saved.site_map() == calc.site_map()
    assert saved.describe() == r.describe()
    assert "physical site map" in saved.describe()
    assert "static response: field" in saved.describe()
    assert "observables: original" in saved.describe()
    assert "equal-time channels: z" in saved.describe()
    assert saved.physical_correlation("z", 1, 0, [1]) == result
    raw = json.loads(path.read_text())
    raw["input"]["model"]["bonds"][0]["J"][0][0] = 9
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="site map"):
        glc.Result.load(path)


def test_covering_rejections():
    m, a, b, rung, weak = chain()
    for groups in [[[a]], [[a], [a.at([1]), b]], [[], [a, b]]]:
        with pytest.raises(ValueError):
            glc.local_product(m, order=1, blocks=groups)
    for selected in [[weak], [rung, rung], [chain()[3]]]:
        with pytest.raises(ValueError):
            glc.local_product(m, order=2, blocks=[[a, b]], strong=selected)
    with pytest.raises(ValueError):
        glc.local_product(m, order=2, strong=[rung])


def test_template_grouped_and_physical_matrix():
    m, a, b, rung, _ = chain()
    unit = glc.block()
    i, j = unit.add_spin(0.5), unit.add_spin(0.5, position=[.5])
    unit.add_exchange(i, j, 1)
    explicit = glc.model()
    v = explicit.add_site(unit)
    explicit.add_exchange(v[j], v[i], [1], .25)
    grouped = glc.local_product(m, blocks=[[a, b]], order=3)
    grouped.add_observable("rung", glc.bond_energy(rung))
    other = glc.local_product(explicit, order=3)
    for calc in [grouped, other]:
        calc.add_excitations(momenta=[[0], [1]])
        calc.add_dynamical_structure_factor({"z": glc.spin(z)})
    r, ref = grouped.run(), other.run()
    assert r.energy_per_cell.coefficients == ref.energy_per_cell.coefficients
    assert r.hopping == ref.hopping
    assert r.expectation("rung", per="cell").coefficients[0] == pytest.approx(-.75)
    assert r["dynamics"]["momenta"] == ref["dynamics"]["momenta"]
    matrix = glc.local_product(m, blocks=[[a, b]], order=3)
    sz = [[.5, 0], [0, -.5]]
    matrix.add_excitations(momenta=[[0], [1]])
    matrix.add_dynamical_structure_factor({"z": glc.onsite([sz, sz])})
    assert matrix.run()["dynamics"]["momenta"] == r["dynamics"]["momenta"]


def test_mixed_matrix_products():
    c = glc.unit_cell([1])
    a, b = c.add_site([0]), c.add_site([.5])
    two = glc.local_space([[0, 0], [0, 2]], {"x": [[0, 1], [1, 0]], "n": [[0, 0], [0, 1]]})
    three = glc.local_space([[0, 0, 0], [0, 3, 0], [0, 0, 7]],
                            {"x": [[0, 1, 0], [1, 0, 2], [0, 2, 0]]})
    m = glc.model(c, sites={a: two, b: three})
    nn = glc.neighbours(c)
    m.add_product(nn, "x", "x", .25)
    q = glc.operator(a, "n")
    calc = glc.local_product(m, order=3)
    calc.add_observable("n", q)
    r = calc.run()
    assert r.energy_per_cell.coefficients[:3] == pytest.approx([0, 0, -1/40])
    assert r.expectation("n", per="cell").coefficients[2] == pytest.approx(1/200)
    with pytest.raises(ValueError):
        _ = r.energy
    calc = glc.high_temperature(m, order=3)
    calc.add_observable("terms", glc.components([glc.product(t, "x", "x") for t in nn]))
    thermal = calc.run()
    assert thermal.expectation("terms", per="cell").order == 2
    assert "local basis" in thermal.describe()
    assert "physical spins per cell" not in thermal.describe()
    for read in (thermal.entropy, thermal.heat_capacity, thermal.log_partition):
        assert read(per="cell").order == 3
        with pytest.raises(ValueError, match="physical spin count"):
            read()
    mixed = glc.model(c, sites={a: glc.spin_site(.5), b: three})
    mixed.add_product(nn, "sz", "x", .1)
    calc = glc.high_temperature(mixed, order=3)
    calc.add_observable("z", glc.operator(a, "sz"))
    calc.add_observable("x", glc.operator(b, "x"))
    assert calc.run().susceptibility("z", "x", per="cell").coefficients[2] == pytest.approx(-1/6)


@pytest.mark.parametrize("classical", [False, True])
def test_named_axis_and_site_request(classical):
    m, a, b, *_ = chain()
    if classical:
        m = glc.as_classical(m)
    direct = glc.high_temperature(m, order=2)
    direct.add_observable(glc.cartesian_spins(site=b))
    direct.add_observable(glc.cartesian_moments(site=a))
    direct.add_observable("pauli", glc.spin([0, 0, 2], site=b))
    explicit = glc.high_temperature(m, order=2)
    for axis, vector in zip("xyz", [x, [0, 1, 0], z]):
        explicit.add_observable("S" + axis, glc.spin(vector, weights=[0, 1]))
    explicit.add_observable(glc.cartesian_moments(weights={a: 1, b: 0}))
    explicit.add_observable("pauli", glc.spin([0, 0, 2], weights=[0, 1]))
    assert json.dumps(glc.native_input(direct.request())) == json.dumps(glc.native_input(explicit.request()))
    with pytest.raises(ValueError, match="site or weights"):
        glc.spin("x", site=a, weights=[0, 1])
    with pytest.raises(ValueError, match="direction"):
        glc.moment("xy")
    with pytest.raises(ValueError, match="site"):
        direct.add_observable("foreign", glc.spin("z", site=chain()[1]))


def test_project_on_translated_spin_and_placed_constituent():
    m, a, b, *_ = chain()
    block = glc.block()
    left, right = block.add_spin(.5), block.add_spin(.5)
    block.add_exchange(left, right, 1)
    ladder = glc.model()
    rung = ladder.add_site(block)
    for model, site, options in [(ladder, rung[right], {}),
                                 (m, b, dict(blocks=[[b.at([1]), a]]))]:
        direct = glc.local_product(model, order=2, **options)
        direct.add_static_response(glc.spin("z", site=site), wavevector=[.5])
        explicit = glc.local_product(model, order=2, **options)
        explicit.add_static_response(glc.spin(z, weights=[0, 1]), wavevector=[.5])
        assert direct.request() == explicit.request()
    assert direct.request()["static_response"]["A"]["weights"] == [-1, 0]


def test_site_field_and_moment():
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    m = glc.model(cell, spin=.5, field=[0, 1, 0])
    m.set_g(a, [[1, 0, 0], [0, 1, 0], [3, 0, 4]])
    m.set_field(a, z)
    for fn in (glc.high_field, glc.local_product):
        calc = fn(m, order=2)
        calc.add_observable("mz", glc.moment(z))
        r = calc.run()
        assert r.energy.coefficients[0] == pytest.approx(-2.5)
        assert r.expectation("mz").coefficients[0] == pytest.approx(2.5)


@pytest.mark.skipif(not glc.has_exact, reason="GMP disabled")
def test_named_exact_and_float():
    c = glc.unit_cell([1, 1], [1, -1])
    a, b = c.add_site([0, 0]), c.add_site([1, 0])
    m = glc.model(c, spin={a: .5, b: Fraction(1, 2)})
    m.add_exchange(glc.neighbours(c), 1)
    for fn in (glc.ising, glc.high_temperature):
        values = []
        for arithmetic in ("rational", "floating"):
            kw = dict(axes={a: z, b: [0, 0, -1]}, algorithm="sites") if fn is glc.ising else {}
            calc = fn(m, order=3, arithmetic=arithmetic, **kw)
            calc.add_observable("ms", glc.spin(z, weights=[1, -1]))
            if fn is glc.ising:
                calc.add_excitations(momenta=[[0, 0]], evaluate_at=Fraction(1, 5))
            result = calc.run()
            assert result.observable_names == ("ms",)
            assert result.expectation("ms").coefficients[0] == (0 if fn is glc.high_temperature else .5)
            if fn is glc.high_temperature:
                assert result.susceptibility("ms").coefficients[1] == .25
                if arithmetic == "rational":
                    text = result.susceptibility("ms").coefficients_text
                    assert list(text) == result["series"]["susceptibility_per_site"]["coefficients"]
            else:
                assert result.hopping
            values.append(result.energy.coefficients)
        assert values[0] == pytest.approx(values[1])


@pytest.mark.parametrize("arithmetic", ["floating", "quad"])
def test_named_spectrum_and_saved_weight(arithmetic, tmp_path, monkeypatch):
    if arithmetic == "quad" and not glc.has_quad:
        pytest.skip("quad disabled")
    m, a, b, *_ = chain()
    calc = glc.local_product(m, blocks=[[a, b]], order=2, arithmetic=arithmetic)
    calc.add_excitations(momenta=[[0], [1]])
    calc.add_dynamical_structure_factor({"uniform": glc.spin("z"), "left": glc.spin("x", site=a)})
    path = tmp_path / "weights.json"
    calc.run(threads=1).save(path)
    r = glc.Result.load(path)
    point, = r.spectrum([[1]], at=0)
    assert point.probes == ("uniform", "left")
    level, = point.levels
    assert level.bands == (0, 1, 2) and level.multiplicity == 3
    assert level.energy == pytest.approx(1)
    assert level.weight("uniform") == pytest.approx(.5)
    assert level.weight("left") == pytest.approx(.125)
    assert point.total_weight("left") == level.weight("left")
    assert json.loads(json.dumps(point)) == point
    with pytest.raises(KeyError):
        level.weight("missing")
    new, = r.spectrum([[0]], probes={"difference": {"left": 2}}, order=1)
    assert new.total_weight_series("difference").order == 1
    assert new.total_weight_series("difference").coefficients[0] == pytest.approx(.5)
    band, = r.branches([0], direction=[1], order=1)
    assert band.multiplicity == 3 and band.energy.order == 1
    assert band.curvature.coefficients == tuple(band["curvature"])
    assert band.slope.coefficients == tuple(band["slope"])
    monkeypatch.setattr(glc._native, "spectrum_json", lambda *a: pytest.fail("diagonalized again"))
    monkeypatch.setattr(glc._quad, "call", lambda *a, **kw: pytest.fail("ran again"))
    saved = r.one_particle_weight("left", momentum=[1, 0])
    assert saved.coefficients == r.series("one_particle_weight_q1_probe1").coefficients
    assert saved.coefficients == point.total_weight_series("left").coefficients
    if arithmetic == "quad":
        assert saved.coefficients_decimal == point.total_weight_series("left").coefficients_decimal
        assert band.energy.coefficients_decimal[0] == pytest.approx(1)
    with pytest.raises(ValueError, match="no saved weight"):
        r.one_particle_weight("left", momentum=[.25])
    with pytest.raises(KeyError):
        r.one_particle_weight("unknown", momentum=[1])


def test_spectral_modes(tmp_path):
    c = glc.unit_cell([1])
    a = c.add_site([0])
    m = glc.model(c, spin=.5, field=[0, 0, 2])
    link = c.bond(a, a, [1])
    m.add_exchange(link, [[-.5, 0, 0], [0, -.5, 0], [0, 0, -1]])
    calc = glc.high_field(m, order=2)
    calc.add_two_particle(momenta=[[.25]])
    calc.add_dynamical_structure_factor({"sx": glc.spin(x)})
    calc.add_static_structure_factor({"sx": glc.spin(x)}, momenta=[[.25]])
    with pytest.raises(ValueError):
        calc.add_excitations(momenta=[[.5]])
    with pytest.raises(ValueError):
        calc.add_isolated_pair(bare_energy=5, momenta=[[.25]])
    r = calc.run()
    assert r.two_particle is not None and r.hopping and r["static_structure"]
    path = tmp_path / "pair.json"
    r.save(path)
    description = glc.Result.load(path).describe()
    assert description == r.describe()
    for text in ("one-particle hopping", "band_series", "dynamical probes: sx",
                 "equal-time channels: sx", "two-particle order 2 probes: sx",
                 "pair_weight_series", "pair_bound_series", "pair_spectrum"):
        assert text in description
    c = glc.unit_cell([1, 1], [1, -1])
    a, b = c.add_site([0, 0]), c.add_site([1, 0])
    m = glc.model(c, spin=.5)
    m.add_exchange(glc.neighbours(c), 1)
    calc = glc.ising(m, order=2, axes=[z, [0, 0, -1]])
    calc.add_isolated_pair(bare_energy=3, momenta=[[0, 0]])
    calc.add_dynamical_structure_factor({"sz": glc.spin(z)})
    isolated = calc.run()
    assert isolated["isolated_pair"]["bare_status"] == "bound"
    assert "isolated pair order 2 probes: sz" in isolated.describe()
    assert "pair_spectrum" not in isolated.describe()
    assert "one-particle hopping" not in isolated.describe()


def test_interactive_help():
    import inspect

    m = glc.model()
    site = m.add_spin(0.5)
    calc = glc.high_temperature(m, order=2)
    for name in glc.__all__:
        obj = getattr(glc, name)
        if callable(obj):
            assert inspect.getdoc(obj), name
    for cls in (type(calc), type(site), type(m.cell.bond(site, site, [1])), glc.unit_cell,
                glc.cylinder, glc.model, glc.block, glc.Model, glc.Block, glc.Result, glc.ExactResult,
                glc.Series, glc.ComplexSeries, glc.ExactSeries):
        for name, value in vars(cls).items():
            if not name.startswith("_") and (callable(value) or isinstance(value, (property, classmethod))):
                assert inspect.getdoc(getattr(cls, name)), (cls, name)
    assert str(inspect.signature(glc.spin_tensor)) == "(*, spin, rank, q)"
    assert str(inspect.signature(calc.add_observable)) == "(name, op=...)"
    assert "continuum" in inspect.getdoc(calc.add_isolated_pair)
    assert "probe" in inspect.getdoc(calc.add_dynamical_structure_factor)
    with pytest.raises(TypeError, match="cartesian_moments"):
        calc.add_observable(glc.magnetic_moments())
    with pytest.raises(ValueError, match="cartesian_moments"):
        calc.add_static_structure_factor(glc.magnetic_moments())


def test_reference_exchanges_translated_block_and_template(tmp_path):
    physical = [[1, .2, 0], [-.2, 1, 0], [0, 0, 1]]
    m, a, b, _, rung = chain(.125, physical)
    j0 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    selected = {rung: j0}
    calc = glc.local_product(m, order=4, blocks=[[b, a.at([1])]], strong=[rung],
                             reference_exchanges=selected)
    selected.clear()
    j0[0][0] = 3
    block = calc.request()["model"]["sites"][0]
    assert block["internal_bonds"][0]["J"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert block["weak_bonds"] == [
        dict(a=0, b=1, J=[[0, .2, 0], [-.2, 0, 0], [0, 0, 0]])]
    first, split = calc.site_map()["exchanges"]
    assert first["target"] == ["bonds", 0] and "weak_target" not in first
    assert split["target"] == ["internal_bonds", 0, 0]
    assert split["weak_target"] == ["weak_bonds", 0, 0]
    assert "internal_bonds   1 -> 0" in calc.describe()
    assert "weak_bonds   1 -> 0" in calc.describe()
    assert glc.local_product(m, order=4, blocks=[[b, a.at([1])]]).request()[
        "model"]["sites"][0]["internal_bonds"][0]["J"] == physical

    dimer = glc.block()
    left = dimer.add_spin(0.5, position=[0])
    right = dimer.add_spin(0.5, position=[.5])
    dimer.add_exchange(left, right, 1)
    dimer.add_exchange(right, left, [[0, -.2, 0], [.2, 0, 0], [0, 0, 0]], part="v")
    for part in ("h0", "v"):
        with pytest.raises(ValueError, match="duplicate internal"):
            dimer.add_exchange(right, left, 1, part=part)
    tiled = glc.model()
    pair = tiled.add_site(dimer)
    tiled.add_exchange(pair[right], pair[left], [1], .125)
    expected = glc.local_product(tiled, order=4).run(threads=1)
    result = calc.run(threads=1)
    assert result.energy_per_cell.coefficients == pytest.approx(expected.energy_per_cell.coefficients)
    path = tmp_path / "translated.json"
    result.save(path)
    assert glc.Result.load(path).site_map() == calc.site_map()


def test_reference_exchanges_limits_and_small_residual():
    m, a, b, rung, _ = chain()

    def calculation(**kw):
        return glc.local_product(m, order=2, blocks=[[a, b]], **kw)

    assert calculation(reference_exchanges={rung: 1}).request() == calculation().request()
    zero = calculation(reference_exchanges={rung: 0})
    assert zero.request() == calculation(strong=[]).request()
    assert zero.site_map()["exchanges"][0]["target"] == ["weak_bonds", 0, 0]
    tiny = calculation(reference_exchanges={rung: 1 - 2**-50})
    assert tiny.request()["model"]["sites"][0]["weak_bonds"][0]["J"][0][0] == 2**-50


def test_reference_exchanges_independent_internal_tensors():
    m = glc.model()
    a, b, c = [m.add_spin(1, [t]) for t in (0, .3, .6)]
    m.add_exchange(a, b, [0], .125)
    bc = m.add_exchange(b, c, [0], [[1, 0, 0], [0, 2, 0], [.25, 0, 3]])
    ca = m.add_exchange(c, a, [0], 2)
    calc = glc.local_product(m, order=2, blocks=[[a, b, c]], strong=[bc, ca],
                             reference_exchanges={ca: Fraction(3, 2),
                                                  bc: [[1, .5, 0], [0, 2, 0], [0, 0, 3]]})
    data = calc.request()["model"]["sites"][0]
    assert data["weak_bonds"][1] == dict(a=1, b=2, J=[[0, -.5, 0], [0, 0, 0], [.25, 0, 0]])
    assert data["weak_bonds"][2] == dict(a=2, b=0, J=[[.5, 0, 0], [0, .5, 0], [0, 0, .5]])
    targets = calc.site_map()["exchanges"]
    assert [t.get("weak_target") for t in targets] == [None, ["weak_bonds", 0, 1],
                                                       ["weak_bonds", 0, 2]]


def test_reference_exchanges_reject_ambiguous_splits():
    m, a, b, rung, other = chain()
    foreign = chain()[3]

    def calculation(mapping, **kw):
        return glc.local_product(m, order=2, blocks=[[a, b]], reference_exchanges=mapping, **kw)

    with pytest.raises(ValueError, match="requires blocks"):
        glc.local_product(m, order=2, reference_exchanges={rung: 1})
    with pytest.raises(ValueError, match="mapping"):
        calculation([rung])
    for key in (foreign, a, 0):
        with pytest.raises(ValueError, match="handles of this model"):
            calculation({key: 1})
    with pytest.raises(ValueError, match="subset of strong"):
        calculation({rung: .5}, strong=[])
    with pytest.raises(ValueError, match="block boundary"):
        calculation({other: .5})
    for bad in ([[1]], True, float("nan"), float("inf"), "1/3"):
        with pytest.raises(ValueError):
            calculation({rung: bad})
