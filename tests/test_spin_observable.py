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
ONE = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def spin_request():
    return dict(model=dict(sites=[dict(spin=1)], field=[0, 0, 8],
                           bonds=[dict(a=0, b=0, delta=[1], J=ONE)]),
                expansion=dict(kind="high_field", order=2),
                observable=dict(kind="bond", bond_indices=[0], tensor=ONE))


def test_valid_spin_request(tmp_path):
    cfg = spin_request()
    path = tmp_path / "request.json"
    path.write_text(json.dumps(glc.native_input(cfg)))
    assert glc.run(cfg)["series"] == glc.run(path)["series"]


@pytest.mark.parametrize("path, key, location", [
    (("model",), "feild", "model"),
    (("model", "sites", 0), "onsit", "model.sites[0]"),
    (("model", "bonds", 0), "D", "model.bonds[0]"),
    (("expansion",), "reference_feilds", "expansion"),
    (("observable",), "weights", "bond observable"),
])
@pytest.mark.parametrize("arithmetic", [
    "floating", pytest.param("quad", marks=pytest.mark.skipif(not glc.has_quad, reason="quad disabled")),
])
def test_unknown_spin_request_key(path, key, location, arithmetic):
    cfg = spin_request()
    target = cfg
    for step in path:
        target = target[step]
    target[key] = Z
    with pytest.raises(ValueError, match=rf"\b{key}\b") as error:
        glc.run(cfg, arithmetic=arithmetic)
    assert location in str(error.value)


def thermal_chain_request(**options):
    return dict(model=dict(sites=[dict(spin=.5)], bonds=[dict(a=0, b=0, delta=[1], J=ONE)]),
                expansion=dict(kind="high_temperature", order=3), **options)


@pytest.mark.parametrize("options", [
    {}, {"conventions": {"note": "free text"}},
    {"limits": {"threads": 1, "max_clusters": 1000}},
    pytest.param({"symmetry": {"enabled": True}},
                 marks=pytest.mark.skipif(not glc.has_spglib, reason="requires spglib search")),
])
def test_spin_request_settings(options):
    cfg = thermal_chain_request(**options)
    assert glc.run(cfg).series("log_partition_per_site").coefficients[2] == pytest.approx(.09375)
    cfg["model"]["field"] = [0, 0, 2]
    assert glc.run(cfg).series("log_partition_per_site").coefficients[2] == pytest.approx(.59375)


@pytest.mark.parametrize("options, location, key", [
    ({"field": [0, 0, 2]}, "request", "field"),
    ({"mu_b": 2.}, "request", "mu_b"),
    ({"order": 5}, "request", "order"),
    ({"observabels": [{"kind": "spin", "name": "m"}]}, "request", "observabels"),
    ({"limits": {"max_clutsers": 1}}, "limits", "max_clutsers"),
    ({"limits": {"require_site_certificat": True}}, "limits", "require_site_certificat"),
    ({"symmetry": {"enabeld": True}}, "symmetry", "enabeld"),
    ({"symmetry": {"enabled": False, "tensor_tolerence": 1e-8}}, "symmetry", "tensor_tolerence"),
    ({"symmetry": {"action": "fixed", "max_byte": 1}}, "symmetry", "max_byte"),
])
@pytest.mark.parametrize("arithmetic", [
    "floating", pytest.param("quad", marks=pytest.mark.skipif(not glc.has_quad, reason="quad disabled")),
])
def test_unknown_spin_settings(options, location, key, arithmetic):
    with pytest.raises(ValueError, match=rf"{location}.*\b{key}\b"):
        glc.run(thermal_chain_request(**options), arithmetic=arithmetic)


@pytest.mark.parametrize("options, key", [
    ({"limits": {"max_clutsers": 1}}, "max_clutsers"),
    ({"symmetry": {"enabeld": True}}, "enabeld"),
])
@pytest.mark.parametrize("expansion", [glc.high_temperature, glc.high_field])
def test_unknown_spin_settings_from_builder(expansion, options, key):
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    m = glc.model(cell, spin=.5, field=[0, 0, 2])
    m.add_exchange(a, a, [1], 1.)
    with pytest.raises(ValueError, match=key):
        expansion(m, order=3, **options).run()


@pytest.mark.parametrize("options, message", [
    ({"field_order": 3}, "place field_order in expansion"),
    ({"limits": {"field_order": 3}}, "place field_order in expansion"),
    ({"reference_fields": [Z]}, "place reference_fields under expansion"),
    ({"symmetry": {"enabeld": True}}, "enabeld"),
    ({"limits": []}, "limits must be an object"),
    ({"symmetry": []}, "symmetry settings must be an object"),
])
def test_spin_setting_diagnostics(options, message):
    for function in (glc.run, glc.symmetry):
        with pytest.raises(ValueError, match=message):
            function(thermal_chain_request(**options))


@pytest.mark.parametrize("options, key", [
    ({"field": Z}, "field"),
    ({"limits": {"max_clutsers": 1}}, "max_clutsers"),
    ({"symmetry": {"enabeld": True}}, "enabeld"),
])
def test_unknown_spin_settings_in_file(tmp_path, options, key):
    cfg = glc.native_input(thermal_chain_request())
    cfg.update(options)
    path = tmp_path / "request.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match=key):
        glc.run(path)
    proc = subprocess.run([CLI, "run", path], text=True, capture_output=True)
    assert proc.returncode != 0 and key in proc.stderr


@pytest.mark.parametrize("key, message", [
    ("S", r"model\.sites\[0\].*\bS\b"),
    ("spin", "native JSON sites require twice_spin"),
    ("particle_grading", "place particle_grading under expansion"),
])
def test_native_site_keys(tmp_path, key, message):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(dict(model=dict(sites=[{key: 1}], field=Z),
                                    expansion=dict(kind="high_field", order=1))))
    with pytest.raises(ValueError, match=message):
        glc.run(path)
    proc = subprocess.run([CLI, "run", path], text=True, capture_output=True)
    assert proc.returncode != 0 and key in proc.stderr


def test_saved_spectrum_checks_model():
    result = glc.run(glc.load_example("tfim_chain_dynamics"), order=2)
    assert result.spectrum([[0]], at=.1)
    saved = result.to_dict()
    saved["input"]["model"]["bonds"][0]["D"] = Z
    with pytest.raises(ValueError, match=r"model\.bonds\[0\].*\bD\b"):
        glc.Result(saved).spectrum([[0]], at=.1)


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


@pytest.mark.parametrize("kind, options, key", [
    ("spin", {}, "directons"),
    ("moment", {}, "directons"),
    ("bond", dict(bond_indices=[0], tensor=ONE), "weights"),
    ("bond", dict(bond_indices=[0], tensors=[ONE]), "weights"),
    ("bond", dict(bond_indices=[0], matrices=[[[0]*4]*4]), "weights"),
    ("onsite", dict(matrices=[SZ]), "weights"),
])
@pytest.mark.parametrize("route", ["observable", "observables", "dynamics",
                                   "static_response", "static_structure", "symmetry"])
def test_misspelled_probe_key(kind, options, key, route):
    cfg = dict(model=dict(sites=[{}], field=Z, bonds=[dict(a=0, b=0, delta=[1], J=ONE)]),
               expansion=dict(kind="high_field", order=1))
    q = dict(kind=kind, name="Q", **options)
    q[key] = [X] if key == "directons" else [1]
    if route == "observables":
        cfg["expansion"]["kind"] = "high_temperature"
        cfg["observables"] = [q]
    elif route in ("dynamics", "static_structure"):
        cfg[route] = dict(probes=[q])
    elif route == "static_response":
        cfg["static_response"] = dict(A=q)
    else:
        cfg["observable"] = q
    with pytest.raises(ValueError, match=key):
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
