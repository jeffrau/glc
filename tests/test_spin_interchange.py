"""Test the public model data without installing either Swim or NumPy."""
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace

import pytest

import glc


identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
frame = ((0, 0, 0), (0.25, 1, 0), (0, 0, 2))
exchange = ((1, 0.125, 0), (-0.125, 1, 0), (0, 0, 2))
transpose = tuple(zip(*exchange))


def swim_model(*terms):
    cell = SimpleNamespace(vectors=[[2, 0, 0]],
                           cartesian_positions=[[0, 0, 0.75], [2.5, 0, 0]],
                           frames=[frame, identity])
    return SimpleNamespace(cell=cell, fields=[[1, 2, 3], [0, 0, 1]], exchanges=list(terms))


def test_import_directed_exchange_and_lab_fields():
    source = swim_model((1, 0, [1, 0, 0], transpose),
                        (0, 1, [-1, 0, 0], exchange),
                        (1, 0, [1, 0, 0], identity),
                        (0, 1, [-1, 0, 0], identity),
                        (0, 0, [1, 0, 0], exchange),
                        (0, 0, [-1, 0, 0], transpose))
    m = glc.model.from_swim(source, spin=Fraction(3, 2))
    source.fields[0][0] = 9
    source.exchanges.clear()
    source.cell.cartesian_positions[1][0] = 0
    data = m.spin_model_data()
    assert data["vectors"] == [(2, 0, 0)]
    assert data["spin"] == 1.5
    assert data["sites"] == [(0, 0, 0.75), (2.5, 0, 0)]
    assert data["frames"] == [frame, identity]
    assert data["fields"] == [(1, 2, 3), (0, 0, 1)]
    assert data["exchanges"] == [
        (0, 1, (-1, 0, 0), ((2, .125, 0), (-.125, 2, 0), (0, 0, 3))),
        (0, 0, (-1, 0, 0), transpose)]
    request = glc.high_temperature(m, order=2, symmetry=False).request()["model"]
    assert request["mu_b"] == 1
    assert len(request["bonds"]) == 2
    assert tuple(request["sites"][0]["field"]) == (1, 2, 3)
    assert tuple(map(tuple, request["sites"][0]["g"])) == frame


def test_export_physical_bond_and_field_override():
    cell = glc.unit_cell([2, 0], [1, 2], coordinates="fractional")
    a = cell.add_site([0, 0])
    b = cell.add_site([1, .5, 2])
    m = glc.model(cell, spin=1, mu_b=Decimal("0.25"), field=[4, 2])
    m.set_field(b, [0, 0, Fraction(3, 2)])
    m.set_g(b, frame)
    m.add_exchange(b, a, [0, 1], exchange)
    data = m.spin_model_data()
    assert data == dict(vectors=[(2, 0, 0), (1, 2, 0)], sites=[(0, 0, 0), (2.5, 1, 2)],
                        frames=[identity, frame], fields=[(1, .5, 0), (0, 0, .375)], spin=1,
                        exchanges=[(1, 0, (0, 1, 0), exchange)])
    data["exchanges"].clear()
    m.set_field(a, [3])
    assert len(m.spin_model_data()["exchanges"]) == 1
    assert data["fields"][0] == (1, .5, 0)


def test_swim_tolerance_preserves_half_weighted_sum():
    partner = [list(row) for row in transpose]
    source = swim_model((0, 1, [0, 0, 0], exchange), (1, 0, [0, 0, 0], partner))
    partner[1][0] += 4.e-12
    m = glc.model.from_swim(source, spin=1)
    assert m.spin_model_data()["exchanges"][0][3][0][1] == .125000000002
    partner[1][0] += 5.e-10
    with pytest.raises(ValueError, match="inconsistent"):
        glc.model.from_swim(source, spin=1)


@pytest.mark.parametrize("term, message", [
    ((0, 1, [0, 0, 0], exchange), "missing reverse"),
    ((0, 0, [0, 0, 0], identity), "single-ion"),
    ((-1, 0, [0, 0, 0], identity), "index"),
    ((1, 2, [0, 0, 0], identity), "index"),
    ((1, 0, [0, 1, 0], identity), "integer shifts"),
    ((1, 0, [.5, 0, 0], identity), "integer shifts"),
])
def test_bad_bonds(term, message):
    with pytest.raises(ValueError, match=message):
        glc.model.from_swim(swim_model(term), spin=.5)


def test_extreme_exchange_does_not_mask_a_bad_reverse():
    large = ((1.e308,)*3,)*3
    source = swim_model((0, 1, [0], large), (1, 0, [0], large))
    m = glc.model.from_swim(source, spin=.5)
    assert m.spin_model_data()["exchanges"][0][-1] == large
    source.exchanges[-1] = (1, 0, [0], ((9.e307,)*3,)*3)
    with pytest.raises(ValueError, match="inconsistent"):
        glc.model.from_swim(source, spin=.5)


def test_classical_and_block_models_rejected():
    block = glc.block()
    block.add_spin(.5)
    for spec in (glc.classical_heisenberg(), block):
        m = glc.model()
        m.add_site(spec)
        with pytest.raises(ValueError, match="quantum"):
            m.spin_model_data()


def test_explicit_uniform_spin_and_all_frames_required():
    source = swim_model()
    with pytest.raises(TypeError, match="Swim spin_model"):
        glc.model.from_swim(object(), spin=1)
    with pytest.raises(TypeError):
        glc.model.from_swim(source)
    for spin in (True, 0, .75, float("inf"), {0: 1, 1: .5}):
        with pytest.raises(ValueError, match="spin"):
            glc.model.from_swim(source, spin=spin)
    source.cell.frames.pop()
    with pytest.raises(ValueError):
        glc.model.from_swim(source, spin=.5)


def test_unsupported_terms_do_not_disappear():
    m = glc.model()
    m.add_spin(1)
    m.add_spin(.5, [.5])
    with pytest.raises(ValueError, match="uniform"):
        m.spin_model_data()
    m = glc.model()
    a = m.add_spin(1)
    m.add_product(a, "sx", a, "sy", [1], 1)
    with pytest.raises(ValueError, match="products"):
        m.spin_model_data()
    m = glc.model()
    m.add_spin(1, onsite=identity)
    with pytest.raises(ValueError, match="onsite"):
        m.spin_model_data()
    m = glc.model()
    m.add_local([[0, 0], [0, 1]], {})
    with pytest.raises(ValueError, match="quantum"):
        m.spin_model_data()
    m = glc.model()
    m.add_spin(.5)
    m.cell.add_site([.5])
    with pytest.raises(ValueError, match="every site"):
        m.spin_model_data()


@pytest.mark.parametrize("bad", [1j, float("inf"), float("nan"),
                                 Decimal("1e400"), Decimal("1e-400"), 10**500])
def test_invalid_numbers(bad):
    m = glc.model(field=[bad])
    m.add_spin(.5)
    with pytest.raises(ValueError):
        m.spin_model_data()
    source = swim_model()
    source.fields[1][1] = bad
    with pytest.raises(ValueError):
        glc.model.from_swim(source, spin=.5)


def test_coefficient_range_and_rounding():
    m = glc.model(mu_b=.25, field=[5.e-324])
    a = m.add_spin(.5)
    with pytest.raises(ValueError):
        m.spin_model_data()
    m.field = [0]
    m.add_exchange(a, a, [1], Fraction(1, 3))
    assert m.spin_model_data()["exchanges"][0][-1][1][1] == 1/3
    m.mu_b, m.field = 2, [1.e308]
    with pytest.raises(ValueError):
        m.spin_model_data()


def test_sheared_square_and_shell_order():
    cell = glc.unit_cell([1, 7], [0, 1])
    a = cell.add_site([0, 0])
    assert cell.neighbours() == glc.neighbours(cell) == (
        cell.bond(a, a, [-1, 7]), cell.bond(a, a, [0, -1]))
    assert [b.shift for b in cell.neighbours(2)] == [(-1, 6, 0), (-1, 8, 0)]


def test_unwrapped_cell_height_and_inclusive_ties():
    cell = glc.unit_cell([1, 0, 0])
    a = cell.add_site([0, 0, 0])
    b = cell.add_site([20, 0, 1.125])
    assert cell.neighbours(tolerance=.125) == (
        cell.bond(a, a, [-1]), cell.bond(a, b, [-20]), cell.bond(b, b, [-1]))
    assert cell.neighbours(2) == (cell.bond(a, b, [-20]),)
    for tolerance in (0, -.1, .5, float("nan")):
        with pytest.raises(ValueError):
            cell.neighbours(tolerance=tolerance)
