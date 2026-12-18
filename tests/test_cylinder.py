"""Independent geometry, winding and momentum tests for infinite cylinders."""
from fractions import Fraction
from math import cos, tau

import pytest

import glc


def square():
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, 8])
    s = m.add_spin(.5)
    m.add_exchange(glc.neighbours(m.cell), [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
    return m, s


@pytest.mark.parametrize("axis,wrap", [
    ((1, 0), (0, 2)), ((1, 0), (1, 3)), ((2, 1), (-1, 3)), ((2, 0), (2, -2)),
    ((0, -3), (-2, 2)), ((-1, 1), (2, 2)), ((101, 100), (100, 99)),
])
def test_integer_quotient_and_embedding(axis, wrap):
    cell = glc.unit_cell([2, 0, 0], [.5, 1, 0], [0, 0, 3], dimension=2)
    a = cell.add_site([.7, -.3, .45], label="a")
    b = cell.add_site([0, 0, 0], label="b")
    m = glc.model(cell, sites={a: glc.spin_site(.5, g=2),
                              b: glc.spin_site(1, field=[1, 0, 0], onsite=[[1,0,0],[0,0,0],[0,0,1]])},
                  field=[0, 0, 5], mu_b=.25, name="mixed")
    m.add_exchange(a, b, [-3, 9], 1)
    tube = glc.cylinder(m, axis=axis, wrap=wrap)
    request = glc.high_temperature(tube.model, order=1).request()["model"]
    assert request["dimension"] == 1 and request["mu_b"] == .25
    assert request["field"] == [0, 0, 5] and request["name"] == "mixed"
    assert len(tube.cells) == len(set(tube.cells)) == abs(axis[0]*wrap[1]-axis[1]*wrap[0])
    assert len(tube.exchanges) == len(tube.cells)
    sites = tube.model.cell.sites
    assert tube.repeat({b: 1, a: .5}) == [s["spin"] for s in request["sites"]]
    assert tube.repeat(["a", "b"]) == [s.label for s in sites]
    assert request["sites"][0]["g"][1][1] == 2
    assert request["sites"][1]["onsite"][2][2] == 1
    assert request["sites"][1]["field"] == [1, 0, 0]
    for i, (r, source) in enumerate(tube.labels):
        site = cell.sites[source]
        for n, w in ((0, 0), (-7, 5), (103, -27)):
            shift = [x+n*t+w*c for x, t, c in zip(r, axis, wrap)]
            assert tube.locate(site, shift) == (sites[i], n)
        expected = cell.cartesian([r[0]+site.position[0], r[1]+site.position[1], site.position[2]])
        assert tube.model.cell.cartesian(sites[i].position) == pytest.approx(expected, abs=1e-10)
    q = [wrap[1]*.125, -wrap[0]*.125, .375]
    assert tube.model.cell.reciprocal_vector(tube.momentum(q)) == pytest.approx(
        cell.reciprocal_vector(q), abs=1e-10)


@pytest.mark.parametrize("axis,wrap", [((1, 0), (0, 2)), ((2, 1), (-1, 3)), ((2, 0), (2, -2))])
def test_reclosing_axis_matches_direct_torus(axis, wrap):
    m = glc.model(glc.unit_cell([1, 0], [.25, 1]))
    a, b = m.add_spin(.5), m.add_spin(1, [.1, .3])
    tensor = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    for site, delta in [(a, (1, 0)), (a, (0, 1)), (b, (0, 0)), (b, (7, -3)), (b, (-2, 1))]:
        m.add_exchange(a, site, delta, tensor)
    tube = glc.cylinder(m, axis=axis, wrap=wrap)
    length = 5

    # Identify sites of the direct torus by adjugate residues, independently
    # of the representative selection and axial carry in the cylinder code.
    u, v = (length*x for x in axis)
    c, d = wrap
    det = abs(u*d-v*c)

    def key(i, x, y):
        return i, (x*d-y*c) % det, (u*y-v*x) % det

    def inventory(model, shifts, endpoints):
        req = glc.high_temperature(model, order=1).request()["model"]
        edges = {}
        for r in shifts:
            for bond in req["bonds"]:
                left, right = endpoints(r, bond["a"], bond["b"], bond["delta"])
                for i, row in enumerate(bond["J"]):
                    for j, value in enumerate(row):
                        entry = tuple(sorted(((left, i), (right, j))))
                        edges[entry] = edges.get(entry, 0) + value
        return edges

    def plane_edges(r, i, j, shift):
        x, y = r
        return key(i, x, y), key(j, x+shift[0], y+shift[1])

    def ring_edges(n, i, j, shift):
        def lift(k, step):
            (x, y), site = tube.labels[k]
            return key(site, x+step*axis[0], y+step*axis[1])
        assert not any(shift[1:])
        return lift(i, n), lift(j, n+shift[0])

    direct = {key(0, x, y): (x, y) for x in range(det) for y in range(det)}
    assert len(direct) == length*len(tube.cells)
    assert inventory(m, direct.values(), plane_edges) == inventory(tube.model, range(length), ring_edges)


def test_width_two_transpose_multiplicity_and_cancellation():
    m = glc.model(glc.unit_cell([1, 0], [0, 1]))
    a = m.add_spin(.5)
    j = [[1, "1/3", 2], [Fraction(1, 6), 0, 3], [-2, 4, 0]]
    m.add_exchange(a, a, [0, 1], j)
    m.add_exchange(a, a, [2, 1], .375)
    m.add_exchange(a, a, [2, 3], -.375)
    tube = glc.cylinder(m, axis=[1, 0], wrap=[0, 2])
    link, = tube.exchanges
    assert link.j == ((2, Fraction(1, 2), 0), (Fraction(1, 2), 0, 7), (0, 7, 0))
    assert link.bond.shift == (0, 0, 0)
    r = glc.high_temperature(tube.model, order=2).run()
    # Tr(H^2)/2 per spin = ||J||_F^2 / 64.
    assert r.log_partition().coefficients[2] == pytest.approx(205/128)


@pytest.mark.skipif(not glc.has_exact, reason="requires GMP")
def test_rational_multiplicity():
    m = glc.model(glc.unit_cell([1, 0], [0, 1]))
    a = m.add_spin(.5)
    m.add_exchange(a, a, [0, 1], "1/3")
    tube = glc.cylinder(m, axis=[1, 0], wrap=[0, 2])
    r = glc.high_temperature(tube.model, order=2, arithmetic="rational").run()
    assert r.log_partition().coefficients[2] == Fraction(1, 48)


@pytest.mark.parametrize("shift", [0, 1, -1])
def test_transverse_selection_and_axial_pair_cutoff(shift):
    m, _ = square()
    tube = glc.cylinder(m, axis=[1, 0], wrap=[shift, 4])
    qx = .125
    calc = glc.high_field(tube.model, order=2)
    calc.add_two_particle(momenta=[])
    calc.add_dynamical_structure_factor({"x": glc.spin([1, 0, 0])})
    result = calc.run()
    for k in range(4):
        qy = (k-shift*qx)/4
        q = tube.momentum([qx, qy])
        assert q == [qx, k]
        point, = result.spectrum([q], order=1)
        weights = point["probes"][0]["band_weights"]
        assert sum(weights) > 0
        for e, w in zip(point["energies"], weights):
            if w > 1e-10:
                assert e == pytest.approx(8-2*(cos(tau*qx)+cos(tau*qy)))
    for radius in [3, 5]:
        point, = result.pair_spectrum([[qx, 1]], cutoff=radius)
        # C(4,2) at zero separation and 4*4 pairs at each positive separation.
        assert len(point["box_energies"]) == 6+16*radius


@pytest.mark.parametrize("width", [3, 4, 5])
def test_winding_enters_at_first_loop(width):
    m, _ = square()
    tube = glc.cylinder(m, axis=(1, 0), wrap=(0, width))

    def energy(model):
        fields = [[0, 0, 8]] * len(model.cell.sites)
        calc = glc.high_field(model, order=width, reference_fields=fields, algorithm="sites")
        return calc.run().energy.coefficients

    p, c = energy(m), energy(tube.model)
    assert c[:width] == pytest.approx(p[:width])
    assert abs(c[width]-p[width]) > 1e-7


def test_reference_axes_and_magnetization():
    m = glc.model(glc.unit_cell([1, 0], [0, 1]))
    s = m.add_spin(1, field=[0, 0, 3])
    m.add_exchange(glc.neighbours(m.cell), -.1)
    tube = glc.cylinder(m, axis=(1, 0), wrap=(1, 3))
    z = [0, 0, 1]
    calc = glc.ising(tube.model, axes=tube.repeat({s: z}), order=2, algorithm="sites")
    calc.add_observable("z", glc.spin(z, weights=tube.repeat([1])))
    r = calc.run()
    assert r.energy.coefficients == pytest.approx([-3.2, 0, 0])
    assert r.expectation("z").coefficients == pytest.approx([1, 0, 0])


def test_matrix_products_and_offsets():
    m = glc.model(glc.unit_cell([1, 0], [0, 1]))
    a = m.add_local([[0, 0], [0, 2]], {"x": [[0, 1], [1, 0]]}, offsets={"x": [.25, .5]})
    m.add_product(a, "x", a, "x", [0, 1], .25)
    tube = glc.cylinder(m, axis=(1, 0), wrap=(0, 2))
    calc = glc.local_product(tube.model, order=2)
    assert calc.request()["model"]["sites"][1]["offsets"]["x"] == pytest.approx([.25, .25, 0])
    assert calc.run().energy_per_cell.coefficients == pytest.approx([0, 0, -.5**2/4])


def test_block_constituents_and_offsets():
    b = glc.block()
    a, d = b.add_spin(.5), b.add_spin(.5, position=[0, .4])
    b.add_exchange(a, d, 1)
    m = glc.model(glc.unit_cell([1, 0], [0, 1]))
    rung = m.add_site(b)
    m.add_exchange(rung[a], rung[d], [0, 1], .1)
    tube = glc.cylinder(m, axis=(1, 0), wrap=(0, 2))
    calc = glc.local_product(tube.model, order=2)
    req = calc.request()["model"]
    assert req["sites"][0]["spins"][1]["position"] == pytest.approx([0, .2, 0])
    assert {(b["left_spin"], b["right_spin"]) for b in req["bonds"]} == {(0,1), (1,0)}
    assert calc.run().energy_per_cell.coefficients[0] == pytest.approx(-1.5)


def test_invalid_cylinders():
    m, a = square()
    for axis, wrap in [([1], [0, 2]), ([1, 2], [2, 4]), ([True, 0], [0, 2]),
                       ([1, 0], [0, 2.0]), ([1, 0], [0, 1]), ([2**31, 0], [0, 3])]:
        with pytest.raises(ValueError):
            glc.cylinder(m, axis=axis, wrap=wrap)
    with pytest.raises(ValueError, match="two-dimensional"):
        glc.cylinder(glc.model(), axis=[1, 0], wrap=[0, 2])
    tube = glc.cylinder(m, axis=[1, 0], wrap=[0, 4])
    for q in [[.125, .125], [0], [0, float("nan")], [0, .25, 0, 0]]:
        with pytest.raises(ValueError):
            tube.momentum(q)
    assert tube.momentum([1.25, -.25]) == [1.25, -1]
    with pytest.raises(ValueError):
        tube.momentum([0, .1], tol=.5)
    with pytest.raises(ValueError):
        tube.locate(tube.model.cell.sites[0], [0, 0])
    for invalid in [[], [1, 1], {a.at([0]): 1}]:
        with pytest.raises(ValueError):
            tube.repeat(invalid)
