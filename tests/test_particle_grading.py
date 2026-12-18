"""High-field spin-pair grading in physical coordinates."""
import copy
import json
import math
import os
from pathlib import Path
import runpy
import subprocess

import pytest
import glc

ROOT = Path(__file__).resolve().parents[1]
CLI = Path(os.environ.get("GLC_TEST_BINARY", ROOT / "build/on/glc"))
examples = runpy.run_path(str(ROOT / "python/examples/particle_grading.py"))
axial, rhombic = examples["axial"], examples["rhombic"]


def diagonal(values):
    return [[e if i == j else 0 for j in range(len(values))] for i, e in enumerate(values)]


def isolated(values):
    return dict(model=dict(sites=[dict(twice_spin=len(values)-1, onsite=diagonal(values))]),
                expansion=dict(kind="high_field", two_particle=True, order=0, momenta=[]))


def graded(cfg, number):
    cfg = copy.deepcopy(cfg)
    cfg["expansion"]["particle_grading"] = [dict(number=number)]
    return cfg


def test_axial_chain_exact(tmp_path):
    r = glc.run(axial(4))
    r.save(tmp_path / "axial.json")
    r = glc.Result.load(tmp_path / "axial.json")
    frame, = r["two_particle"]["particle_grading"]
    assert frame["source"] == "axial" and frame["axis"] == [0, 0, 1]
    assert frame["gaps"] == [0, 5, 8] and frame["double_interaction"] == -2
    assert "grading_warning" not in r["two_particle"]
    assert r["two_particle"]["compact_solves"] > 0
    q = [[0], [.173], [.25], [.5]]
    poles = r.pair_bound_series(q, cutoff=16, mesh=48)
    boxes = r.pair_spectrum(q, cutoff=40, mesh=64, at=.5)
    for (k,), point, box in zip(q, poles, boxes, strict=True):
        c2 = math.cos(math.pi*k)**2
        pole, = point["shells"][0]["poles"]
        assert pole["energy"] == pytest.approx([8, 0, -2*c2, 0, 0], abs=1e-12)
        assert [w[0][0][0] for w in pole["tensor"]] == pytest.approx(
            [1, 0, -c2, 0, 0], abs=1e-12)
        assert box["box_energies"][0] == pytest.approx(8-.5*c2, abs=1e-12)
        assert box["response"]["groups"][0]["tensor"][0][0][0] == pytest.approx(
            1-.25*c2, abs=1e-12)


def test_grading_is_a_choice():
    # Both assignments are consistent. The same laboratory operator
    # creates a single in one calculation and a double in the other.
    cfg = isolated([0, 5, 3])
    cfg["expansion"]["momenta"] = [[0]]
    cfg["dynamics"] = dict(probes=[dict(kind="spin", direction=[1, 0, 0])])
    automatic = glc.run(cfg)
    with pytest.warns(UserWarning, match="physical interpretation"):
        changed = glc.run(graded(cfg, diagonal([0, 2, 1])))
    for result, gaps, weights in [(automatic, [0, 5, 3], [.5, 0]),
                                  (changed, [0, 3, 5], [0, .5])]:
        frame, = result["two_particle"]["particle_grading"]
        assert frame["gaps"] == pytest.approx(gaps)
        assert frame["double_interaction"] == pytest.approx(gaps[2]-2*gaps[1])
        for name, weight in zip(("one", "two"), weights):
            assert result.series(name+"_particle_weight_q0_probe0").coefficients[0] == pytest.approx(weight)


def test_zero_field_no_dipole():
    # S=2. sum_m m E_m = 0. The lowest excited level is grade three.
    cfg = isolated([0, 5, 3, 1, 2])
    row, = glc.run(cfg)["two_particle"]["particle_grading"]
    assert row["axis"] == pytest.approx([0, 0, 1])
    assert row["gaps"] == pytest.approx([0, 5, 3, 1, 2])
    row, = glc.run(isolated([2, 1, 3, 5, 0]))["two_particle"]["particle_grading"]
    assert row["axis"] == pytest.approx([0, 0, -1])
    assert row["gaps"] == pytest.approx([0, 5, 3, 1, 2])


@pytest.mark.parametrize("levels,message", [
    ([0, 0, 0], "degenerate"), ([0, 1, 0], "degenerate"), ([1, 0, 1], "fully polarized")])
def test_auto_fails_closed(levels, message):
    with pytest.raises(ValueError, match=message):
        glc.run(isolated(levels))


@pytest.mark.parametrize("entry,message", [
    (None, "particle_grading"), ("guess", "particle_grading"), ({"number": []}, "dimension"),
    ({"number": diagonal([0, 1])}, "dimension"), ({"number": diagonal([1, 0, 2])}, "grade zero"),
    ({"number": diagonal([0, 1, 1])}, "integer"), ({"number": diagonal([0, 1, 2.2])}, "integer"),
    ({"number": [[0, 1, 0], [0, 1, 0], [0, 0, 2]]}, "Hermitian"),
    ({"number": [[.5, .5, 0], [.5, .5, 0], [0, 0, 2]]}, "mixes distinct"),
    ({"number": diagonal([False, 1, 2])}, "entries"),
    ({"number": diagonal([0, 1, 2]), "axis": [0, 0, 1]}, "particle_grading")])
def test_reject_bad_matrix(entry, message):
    cfg = isolated([0, 2, 4])
    cfg["expansion"]["particle_grading"] = [entry]
    with pytest.raises(ValueError, match=message):
        glc.run(cfg)


def test_unsupported_grading_requests():
    cfg = graded(isolated([0, 2, 4]), diagonal([0, 1, 2]))
    for change in [dict(two_particle=False), dict(kind="ising"), dict(kind="high_temperature"),
                   dict(arithmetic="rational"), dict(particle_grading=[])]:
        modified = copy.deepcopy(cfg)
        modified["expansion"].update(change)
        with pytest.raises(ValueError, match="particle_grading"):
            glc.run(modified)
    with pytest.raises(ValueError, match="degenerate"):
        glc.run(graded(isolated([0, 1, 0]), diagonal([0, 1, 2])))


def test_explicit_and_automatic_resonances():
    # An Sz-dependent transverse perturbation reaches grade four from
    # grade one in three steps. Even an order-one request must reject it.
    cfg = isolated([0, 1, 2, 3, 1])
    cfg["model"]["sites"].append(dict(onsite=diagonal([0, 4])))
    cfg["model"]["bonds"] = [dict(a=0, b=1, delta=[0],
                                 J=[[0, 0, .5], [0, 0, 0], [0, 0, 0]])]
    cfg["expansion"]["order"] = 1
    for explicit in (False, True):
        if explicit:
            cfg["expansion"]["particle_grading"] = [dict(number=diagonal(range(5))), "auto"]
        with pytest.raises(RuntimeError, match="two-particle resonance in sector 1"):
            glc.run(cfg)


def test_explicit_roundtrip_and_cli(tmp_path):
    cfg = rhombic()
    implicit = copy.deepcopy(cfg)
    del implicit["expansion"]["particle_grading"]
    with pytest.raises(ValueError, match="no conserved spin projection"):
        glc.run(implicit)
    with pytest.raises(ValueError, match="mixes distinct"):
        bad = copy.deepcopy(cfg)
        bad["expansion"]["particle_grading"][0]["number"] = diagonal([0, 1, 2])
        glc.run(bad)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(glc.native_input(cfg)))
    with pytest.warns(UserWarning, match="Explicit particle grading"):
        result = glc.run(path)
    assert "physical interpretation" in result.two_particle.grading_warning
    grades = result.two_particle.particle_grading
    assert list(grades) == result["two_particle"]["particle_grading"]
    assert [x["source"] for x in grades] == ["explicit", "axial"]
    assert grades[0]["gaps"] == pytest.approx([0, 3.85, 6.1])
    assert abs(complex(*grades[0]["spin_from_vacuum"][2][2])) == pytest.approx(.55/3.05)
    run = subprocess.run([CLI, "run", path], capture_output=True, text=True, check=True)
    assert "Explicit particle grading" in run.stderr
    assert json.loads(run.stdout)["two_particle"] == result["two_particle"]
    result.save(path)
    assert glc.Result.load(path).pair_spectrum([[0]], at=.1, cutoff=5) == result.pair_spectrum(
        [[0]], at=.1, cutoff=5)


def test_grading_against_ed_and_rotations():
    pytest.importorskip("numpy")
    checks = runpy.run_path(str(ROOT / "scripts/check_particle_grading.py"))
    with pytest.warns(UserWarning, match="Explicit particle grading"):
        result = glc.run(rhombic(6))
    assert max(checks["ed_errors"](result, .16).values()) < 2e-11
    assert checks["all_assignments"]()["assignments"] == 120
    assert max(checks["rotated_chain"]()["errors"].values()) < 1e-11
    assert checks["rotated_cells"]()["max_error"] < 2e-11
    assert checks["explicit_cells"]()["errors"]["gaps"] < 1e-8


@pytest.mark.parametrize("u", [-6, -5, -4, 3])
def test_zero_field_level_crossing(u):
    # As the double passes through the single, XY exchange keeps them
    # decoupled. The positive U case has a pole above the continuum.
    cfg = axial(4)
    del cfg["model"]["field"]
    cfg["model"]["sites"][0]["onsite"] = diagonal([0, 5, 10+u])
    r = glc.run(cfg)
    q = .13
    t2 = 4*math.cos(math.pi*q)**2
    p, = r.pair_bound_series([[q]], cutoff=10, mesh=32)[0]["shells"][0]["poles"]
    assert p["status"] == ("bound" if u < 0 else "antibound")
    assert p["energy"] == pytest.approx([10+u, 0, t2/u, 0, 0], abs=1e-12)
    assert [w[0][0][0] for w in p["tensor"]] == pytest.approx(
        [1, 0, -t2/u**2, 0, 0], abs=1e-12)


def test_explicit_grading_restricts_symmetry():
    # H0, SzSz, vacuum and excited energies respect a half translation.
    # A different number inside the doublet breaks the retained subspace.
    cfg = axial(1)
    del cfg["dynamics"]
    m = cfg["model"]
    del m["field"]
    m["sites"] = [dict(twice_spin=2, position=[i/2], onsite=diagonal([0, 3, 3]))
                  for i in range(2)]
    m["bonds"] = [dict(a=i, b=1-i, delta=[i], J=diagonal([0, 0, 1])) for i in range(2)]
    cfg["symmetry"] = dict(enabled=True, action="explicit", require_reduction=True,
                           generators=[dict(rotation=diagonal([1, 1, 1]), translation=[.5, 0, 0])])
    assert glc.symmetry(cfg)["verified_operations"] == 2
    cfg["expansion"]["particle_grading"] = ["auto", dict(number=diagonal([0, 2, 1]))]
    for f in (glc.symmetry, glc.run):
        with pytest.raises(ValueError, match="retained_leakage"):
            f(cfg)


def test_explicit_connected_chain():
    checks = runpy.run_path(str(ROOT / "scripts/check_particle_grading.py"))
    assert checks["connected_chain"]()["max_error"] < 2e-12


def test_scalar_offset_and_tilted_field():
    reference = axial(3)
    reference["model"]["field"] = [2, -3, 5]
    for offset in (0., 1.e10):
        reference["model"]["sites"][0]["onsite"] = diagonal([offset]*3)
        r = glc.run(reference)
        row, = r["two_particle"]["particle_grading"]
        assert row["gaps"] == pytest.approx([0, math.sqrt(38), 2*math.sqrt(38)], abs=1e-12)
        assert row["double_interaction"] == 0
        assert row["vacuum_energy"] == pytest.approx(offset-math.sqrt(38), rel=1e-15)
        if offset:
            assert r.series("energy_per_cell").coefficients[1:] == pytest.approx(
                zero.series("energy_per_cell").coefficients[1:], abs=1e-12)
            assert r.series("two_particle_weight_q1_probe0").coefficients == pytest.approx(
                zero.series("two_particle_weight_q1_probe0").coefficients, abs=1e-12)
        else:
            zero = r
