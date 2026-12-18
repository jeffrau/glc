"""Physical spin in Python, native JSON compatibility and exact validation."""
import copy
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess

import pytest

import glc

HALF = Fraction(1, 2)
THREE_HALVES = Fraction(3, 2)
CLI = Path(os.environ.get("GLC_TEST_BINARY", Path(__file__).resolve().parents[1] /
                          "build/python-interface/glc"))


def request(*sites):
    return dict(model=dict(sites=list(sites), field=[0, 0, 1]),
                expansion=dict(kind="high_field", order=2, excitations=False))


def test_physical_dictionary_and_native_round_trip(tmp_path):
    cfg = request(dict(spin=THREE_HALVES), dict(spin=1, position=[.5]))
    original = copy.deepcopy(cfg)
    raw = glc.native_input(cfg)
    assert raw["model"]["sites"] == [dict(twice_spin=3), dict(twice_spin=2, position=[.5])]
    assert glc.native_input(raw) == raw
    path = tmp_path / "input.json"
    path.write_text(json.dumps(raw))
    result = glc.run(cfg)
    assert result.series("energy_per_cell").coefficients == pytest.approx([-2.5, 0, 0])
    assert result["input"]["model"] == raw["model"]
    assert glc.run(raw)["series"] == glc.run(path)["series"] == result["series"]
    assert json.loads(subprocess.check_output([CLI, "run", path]))["series"] == result["series"]
    result.save(path)
    saved = glc.Result.load(path)
    assert saved["input"]["model"] == raw["model"]
    assert glc.run(saved["input"])["series"] == result["series"]
    raw["model"]["sites"][1]["position"][0] = 0
    assert cfg == original


@pytest.mark.parametrize("bad", [None, False, True, 0, -1, 2**30, Fraction(2**31-1, 2),
                                 Fraction(1, 3), Fraction(3, 2) + Fraction(1, 10**80),
                                 math.nextafter(1.5, 2), math.inf, math.nan, "3/2",
                                 Decimal("1.5000000000000000000001"), Decimal("NaN"), 1j])
def test_invalid_spin_before_serialization(bad):
    cfg = request(dict(spin=bad))
    for f in (glc.native_input, glc.run, glc.symmetry):
        with pytest.raises(ValueError, match=r"model\.sites\[0\]\.spin"):
            f(cfg)
    for builder in (glc.Model(), glc.Block()):
        with pytest.raises(ValueError, match="spin"):
            builder.add_spin(spin=bad)
    with pytest.raises(ValueError, match="spin"):
        glc.spin_tensor(spin=bad, rank=0, q=0)


@pytest.mark.parametrize("bad", [dict(spin=1, twice_spin=2), dict(S=1), dict(twice_spin=True),
                                 dict(twice_spin=1.9), dict(twice_spin=0), dict(twice_spin=2**31-1),
                                 dict(kind="local", h0=[[0, 0], [0, 1]], spin=1)])
def test_no_conflicts_or_truncation(bad):
    with pytest.raises(ValueError, match="spin"):
        glc.run(request(bad))


def test_misplaced_spin():
    cfg = request({})
    cfg["model"]["spin"] = 1
    with pytest.raises(ValueError, match="spin"):
        glc.run(cfg)


def test_native_file_cannot_silently_default(tmp_path):
    path = tmp_path / "wrong.json"
    for site in (dict(spin=1), dict(twice_spin=2.5), dict(spin=1, twice_spin=1)):
        path.write_text(json.dumps(request(site)))
        for f in (glc.run, glc.symmetry):
            with pytest.raises(ValueError, match="spin"):
                f(path)


def test_exactly_representable_legacy_numbers():
    for s in (1.5, Decimal("1.5"), THREE_HALVES):
        assert glc.native_input(request(dict(spin=s)))["model"]["sites"] == [dict(twice_spin=3)]
    assert glc.native_input(request(dict(spin=50)))["model"]["sites"] == [dict(twice_spin=100)]
    assert glc.run(request({}))["series"] == glc.run(request(dict(spin=HALF)))["series"]


def test_large_spin_native_round_trip(tmp_path):
    cfg = request(dict(spin=Fraction(201, 2)))
    cfg["expansion"]["reference_fields"] = [[0, 0, 2]]
    raw = glc.native_input(cfg)
    assert raw["model"]["sites"] == [dict(twice_spin=201)]
    path = tmp_path / "large.json"
    path.write_text(json.dumps(raw))
    r = glc.run(cfg)
    assert r.series("energy_per_site").coefficients == pytest.approx([-201, 100.5, 0])
    assert glc.run(raw)["series"] == glc.run(path)["series"] == r["series"]
    assert json.loads(subprocess.check_output([CLI, "run", path]))["series"] == r["series"]
    for bad in (2**31 - 1, 2**32 + 1, 2**64 - 1):
        path.write_text(json.dumps(request(dict(twice_spin=bad))))
        with pytest.raises(ValueError, match="twice_spin"):
            glc.run(path)


@pytest.mark.parametrize("g,curie", [
    (2, 1),
    (0, 0),
    ([[1, 0, 7], [0, 2, 0], [3, 0, 4]], 25/4),
])
def test_g_constructor_and_setter_agree(g, curie):
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    setter = glc.model(cell, spin=0.5)
    setter.set_g(a, g)
    site = glc.model(cell, sites={a: glc.spin_site(0.5, g=g)})
    incremental = glc.model()
    incremental.add_spin(0.5, g=g)
    requests = []
    for m in (setter, site, incremental):
        m.add_exchange(glc.neighbours(m.cell), 1)
        calc = glc.high_temperature(m, order=2, symmetry=False)
        calc.add_observable("mz", glc.moment([0, 0, 1]))
        requests.append(calc.request())
        chi = calc.run(threads=1).susceptibility("mz")
        assert chi.coefficients == pytest.approx((0, curie))
    assert requests[0] == requests[1] == requests[2]
    raw = copy.deepcopy(requests[0])
    raw["model"]["sites"][0]["g"] = g
    assert glc.native_input(raw) == glc.native_input(requests[0])
    assert raw["model"]["sites"][0]["g"] == g


def test_g_block_and_exact_input():
    g = Fraction(7, 3)
    diagonal = [[g, 0, 0], [0, g, 0], [0, 0, g]]
    unit = glc.block()
    unit.add_spin(0.5, g=g)
    m = glc.model()
    m.add_site(unit)
    cfg = glc.local_product(m, order=2).request()
    assert cfg["model"]["sites"][0]["spins"][0]["g"] == diagonal
    legacy = glc.Model()
    legacy.add_spin(0.5, g=g)
    assert legacy.to_dict()["sites"][0]["g"] == diagonal
    cfg["model"]["sites"][0]["spins"][0]["g"] = 2
    cfg["model"]["field"] = [0, 0, 1]
    assert glc.run(cfg).energy.coefficients[0] == -1
    m = glc.model()
    m.add_spin(0.5, g=g)
    calc = glc.high_temperature(m, order=2, arithmetic="rational", symmetry=False)
    calc.add_observable("mz", glc.moment([0, 0, 1]))
    assert glc.native_input(calc.request())["model"]["sites"][0]["g"][1][1] == "7/3"
    if glc.has_exact:
        assert calc.run(threads=1).susceptibility("mz").coefficients == (0, g*g/4)
    huge = Fraction(10**400, 3)
    m = glc.model()
    m.add_spin(0.5, g=huge)
    request = glc.high_temperature(m, order=2, arithmetic="rational").request()
    assert glc.native_input(request)["model"]["sites"][0]["g"][0][0] == str(huge)


@pytest.mark.parametrize("bad", [True, math.inf, math.nan, [2, 2, 2], [[1, 2], [3, 4]], 1j])
def test_invalid_g_rejected_at_construction(bad):
    m = glc.model()
    with pytest.raises(ValueError):
        m.add_spin(0.5, g=bad)
    assert not m.cell.sites
    with pytest.raises(ValueError):
        glc.block().add_spin(0.5, g=bad)


def block_model():
    block = glc.Block()
    block.add_spin(spin=HALF)
    block.add_spin(spin=1, position=[.125])
    m = glc.Model(field=[0, 0, 1])
    m.add_spin(spin=THREE_HALVES)
    m.add_site(block, position=[.5])
    return m


def test_builder_request_and_block_constituents():
    m = block_model()
    cfg = m.request(order=1, excitations=False)
    assert cfg["model"] == m.to_dict()
    a, b = cfg["model"]["sites"]
    assert a["spin"] == THREE_HALVES and isinstance(a["spin"], Fraction)
    assert [s["spin"] for s in b["spins"]] == [HALF, 1]
    assert type(b["spins"][1]["spin"]) is int
    raw = glc.native_input(cfg)
    assert [s["twice_spin"] for s in raw["model"]["sites"][1]["spins"]] == [1, 2]
    result = glc.run(cfg)
    assert result.series("energy_per_cell").coefficients == pytest.approx([-3, 0])
    assert result["input"]["model"] == raw["model"]
    assert result["series"] == glc.run(raw)["series"]
    b["spins"][1]["spin"] = Fraction(1, 3)
    with pytest.raises(ValueError, match=r"sites\[1\]\.spins\[1\]\.spin"):
        glc.run(cfg)
    assert m.to_dict()["sites"][1]["spins"][1]["spin"] == 1


@pytest.mark.skipif(not glc.has_spglib, reason="spglib disabled")
def test_symmetry_native_and_python():
    for cfg in (request(dict(spin=THREE_HALVES), dict(spin=1, position=[.5])),
                block_model().request(order=1, excitations=False)):
        a = glc.symmetry(cfg)
        b = glc.symmetry(glc.native_input(cfg))
        assert a["verified_operations"] == b["verified_operations"] > 0
        assert a["operations"] == b["operations"]


def test_site_conversion_preserves_spin_operation():
    cfg = request(dict(spin=HALF))
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    cfg["symmetry"] = dict(enabled=True, action="explicit",
                           generators=[dict(rotation=identity, spin=identity)])
    assert glc.native_input(cfg)["symmetry"] == cfg["symmetry"]
    assert glc.symmetry(cfg)["verified_operations"] == 1


def test_physical_tensor_and_legacy_calls():
    modern = glc.spin_tensor(spin=THREE_HALVES, rank=2, q=0)
    assert len(modern) == 4
    assert len(glc.spin_tensor(spin=3, rank=2, q=0)) == 7
    with pytest.warns(DeprecationWarning, match="2S"):
        assert glc.spin_tensor(3, 2, 0) == modern
    with pytest.warns(DeprecationWarning, match="2S"):
        assert glc.spin_tensor(twice_spin=3, rank=2, q=0) == modern
    with pytest.raises(TypeError):
        glc.spin_tensor(3, spin=1, rank=2, q=0)
    with pytest.raises(TypeError):
        glc.spin_tensor(twice_spin=3, spin=1, rank=2, q=0)


@pytest.mark.skipif(not glc.has_exact, reason="rational solver disabled")
def test_rational_mapping_and_native_file(tmp_path):
    cfg = request(dict(spin=HALF))
    cfg["model"]["field"][-1] = HALF
    cfg["expansion"] = dict(kind="high_temperature", order=3, arithmetic="rational")
    raw = glc.native_input(cfg)
    assert raw["model"]["field"][-1] == "1/2"
    assert raw["model"]["sites"] == [dict(twice_spin=1)]
    result = glc.run(cfg)
    assert result.series("energy_per_site").coefficients == (0, Fraction(-1, 16), 0)
    path = tmp_path / "exact.json"
    path.write_text(json.dumps(raw))
    assert result["series"] == glc.run(path)["series"]
    cfg["model"]["sites"][0]["spin"] = 1
    with pytest.raises(ValueError, match="spin 1/2"):
        glc.run(cfg)


def test_editable_example_uses_physical_spin():
    # Read packaged data only. No example solver runs.
    for mode in ("floating", "rational"):
        cfg = glc.load_example("anisotropic_chain", arithmetic=mode)
        assert all(s["spin"] == HALF for s in cfg["model"]["sites"])
        cfg["model"]["sites"][0]["spin"] = THREE_HALVES
        assert glc.native_input(cfg)["model"]["sites"][0]["twice_spin"] == 3
    assert glc.load_example("heisenberg_square_spin_one")["model"]["sites"][0]["spin"] == 1
