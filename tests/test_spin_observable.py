"""Small synthetic spin probes shared by the CLI and Python API."""
import json
import os
from pathlib import Path
import subprocess

import pytest

import glc

CLI = Path(os.environ.get("GLC_TEST_BINARY", Path(__file__).resolve().parents[1] /
                          "build/python-interface/glc"))
X, Z = [1, 0, 0], [0, 0, 1]
SX, SZ = [[0, .5], [.5, 0]], [[.5, 0], [0, -.5]]


def tilted_cell(probe):
    bonds = [dict(a=0, b=1, delta=[0], J=[[0, 0, -.5], [0, 0, 0], [-1, 0, 0]]),
             dict(a=1, b=0, delta=[1], J=[[0, 0, -1], [0, 0, 0], [-.5, 0, 0]])]
    return dict(model=dict(sites=[{}, {}], bonds=bonds),
                expansion=dict(kind="ising", algorithm="sites", reference_axes=[Z, X],
                               order=4, excitations=False),
                observable=probe)


def measured(probe):
    return glc.run(tilted_cell(probe)).series("observable_per_site").coefficients


def test_tilted_cell_reference():
    reference = measured(dict(kind="onsite", matrices=[SZ, SX]))
    assert reference == pytest.approx([.5, 0, -1/32, 0, -3/1024])
    a = measured(dict(kind="spin", direction=Z, weights=[1, 0]))
    b = measured(dict(kind="spin", direction=X, weights=[0, 1]))
    assert tuple(x + y for x, y in zip(a, b)) == pytest.approx(reference)
    assert measured({}) == measured(dict(kind="spin", direction=Z))
    assert measured({})[0] == pytest.approx(.25)


@pytest.mark.parametrize("kind", ["spin", "moment"])
@pytest.mark.parametrize("route", ["observable", "observables", "dynamics",
                                   "static_response", "static_structure", "symmetry"])
def test_misspelled_probe_key(kind, route):
    cfg = dict(model=dict(sites=[{}], field=Z), expansion=dict(kind="high_field", order=1))
    q = dict(kind=kind, name="Q", directons=[X])
    if route == "observables":
        cfg["expansion"]["kind"] = "high_temperature"
        cfg["observables"] = [q]
    elif route in ("dynamics", "static_structure"):
        cfg[route] = dict(probes=[q])
    elif route == "static_response":
        cfg["static_response"] = dict(A=q)
    else:
        cfg["observable"] = q
    with pytest.raises(ValueError, match="directons"):
        (glc.symmetry if route == "symmetry" else glc.run)(cfg)


def test_cli_rejects_unknown_key(tmp_path):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(tilted_cell(dict(kind="spin", directions=[Z, X]))))
    with pytest.raises(ValueError, match="directions"):
        glc.run(path)
    proc = subprocess.run([CLI, "run", path], text=True, capture_output=True)
    assert proc.returncode != 0 and "directions" in proc.stderr


@pytest.mark.parametrize("mode", ["high_field", "local_product"])
@pytest.mark.parametrize("invalid", [dict(weights=[Z, X]), dict(direction=[Z, X]),
                                     dict(weights=[1, True]), dict(weights=[1]),
                                     dict(direction=[None]), dict(reference_axes=[Z, X])])
def test_invalid_projection(mode, invalid):
    cfg = dict(model=dict(sites=[{}, {}], field=Z), expansion=dict(kind=mode, order=1),
               observable=dict(kind="spin", **invalid))
    with pytest.raises(ValueError, match=next(iter(invalid))):
        glc.run(cfg)


@pytest.mark.parametrize("kind", ["spin", "moment"])
def test_directions_must_not_fall_back_to_uniform_z(kind):
    with pytest.raises(ValueError, match="directions"):
        measured(dict(kind=kind, directions=[Z, X]))


@pytest.mark.skipif(not glc.has_exact, reason="rational solver disabled")
def test_exact_rejects_unknown_spin_key():
    cfg = dict(model=dict(sites=[{}, {}]), expansion=dict(kind="high_temperature", order=2),
               observable=dict(kind="spin", directions=[Z, X]))
    with pytest.raises(ValueError, match="directions"):
        glc.run(cfg, arithmetic="rational")


def test_mixed_spin_onsite_matrices():
    # In a z field, 2 Sz on a spin half plus -3 Sz on a spin one equals -2 per cell.
    cfg = dict(model=dict(sites=[{}, dict(twice_spin=2)], field=Z),
               expansion=dict(kind="high_field", order=2, excitations=False))
    onsite = dict(kind="onsite", matrices=[[[1, 0], [0, -1]],
                                           [[-3, 0, 0], [0, 0, 0], [0, 0, 3]]])
    for q in (onsite, dict(kind="spin", direction=Z, weights=[2, -3])):
        result = glc.run(dict(cfg, observable=q))
        assert result.series("observable_per_cell").coefficients == pytest.approx([-2, 0, 0])


@pytest.mark.parametrize("field,c20,c22,reverse,scale", [
    (.25, 232513/322486272, -7098733/23219011584, False, 1),
    (1, -229501/1289945088, -8265941/92876046336, False, 1),
    (.25, 232513/322486272, -7098733/23219011584, True, 1),
    (.25, 232513/322486272, -7098733/23219011584, False, 3),
])
def test_long_ground_state_contractions(field, c20, c22, reverse, scale):
    # Boundary XXZ moment (Jimbo et al., hep-th/9411112, Eq. 4.19).
    # At most n sites change on a returning path at order n. The next
    # unflipped down spin contributes -Sz/2 on the last active spin.
    n = 22
    indices = list(range(n))
    if reverse:
        indices.reverse()
    h = [-field] + [0]*(n-2) + [0.5]
    m = glc.model()
    sites = {i: m.add_spin(0.5, [i/n], field=[0, 0, scale*h[i]]) for i in indices}
    for i in range(n-1):
        m.add_exchange(sites[i], sites[i+1], [0], scale)
    c = glc.ising(m, axes=[[0, 0, (-1)**(i+1)] for i in indices], algorithm="sites", order=n)
    c.add_observable("end", glc.spin([0, 0, 2], weights=[int(i == 0) for i in indices]))
    moment = c.run(threads=1).expectation("end", per="cell").coefficients
    assert moment[0] == -1
    assert all(x == 0 for x in moment[1::2])
    assert moment[20::2] == pytest.approx([c20, c22], abs=2e-13, rel=0)
