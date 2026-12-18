"""Validation of exact inputs, explicit approximation and independent reloading."""

from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
import json

import pytest

import glc

enabled = pytest.mark.skipif(not glc.has_exact, reason="rational arithmetic disabled")


def model():
    return {
        "model": {
            "field": [0, 0, 1],
            "sites": [{}, {}],
            "bonds": [
                {"a": 0, "b": 1, "delta": [0], "J": [["6/5", 0, 0], [0, "1/5", 0], [0, 0, 1]]}
            ],
        },
        "expansion": {
            "kind": "ising",
            "algorithm": "sites",
            "order": 4,
            "reference_axes": [[0, 0, 1], [0, 0, 1]],
        },
        "observable": {"kind": "moment"},
    }


def test_coefficients_text_large_exact_values():
    raw = ["0", "-1/3", "1" + "0"*5000, "0"]
    series = glc.ExactSeries("x", dict(variable="beta", normalization="per cell",
                                      known_order=3, coefficients=raw))
    assert json.dumps(series.coefficients_text) == json.dumps(raw)


def test_load_without_solver(tmp_path):
    path = tmp_path / "exact.json"
    data = {
        "schema_version": 2,
        "arithmetic": "rational",
        "computed_order": 1,
        "backend": "ising",
        "coefficient_encoding": "reduced_fraction",
        "series": {
            "energy_per_site": {
                "known_order": 1,
                "variable": "lambda",
                "normalization": "per site",
                "coefficients": ["-1/3", "0"],
            }
        },
    }
    path.write_text(json.dumps(data))
    result = glc.Result.load(path)
    assert isinstance(result, glc.ExactResult)
    assert "ising   rational" in result.describe()
    assert "lambda order 1: energy_per_site" in result.describe()
    energy = result.series("energy_per_site")
    assert energy.coefficients == (F(-1, 3), F(0))
    with pytest.raises(TypeError, match="to_numeric"):
        _ = result.coefficients_hex
    assert tuple(map(float.fromhex, energy.to_numeric().coefficients_hex)) == (-1/3, 0)
    assert energy.to_numeric().coefficients == pytest.approx([-1 / 3, 0])
    with pytest.raises(TypeError, match="to_numeric"):
        glc.pade(energy, 0, 1)
    entry = data["series"]["energy_per_site"]
    entry["coefficients"] = ["1/" + "1" + "0" * 5000, "0"]
    assert glc.ExactResult(data).series("energy_per_site").coefficients[0] == F(1, 10**5000)
    for bad in (["-1/3"], ["-2/6", "0"], ["-1/3", 0]):
        data["series"]["energy_per_site"]["coefficients"] = bad
        with pytest.raises(ValueError):
            glc.ExactResult(data)
    if not glc.has_exact:
        with pytest.raises(ValueError, match="GLC_WITH_EXACT"):
            glc.run(model(), arithmetic="rational")


def test_saved_source_weights_without_solver():
    # Keep a coefficient and weight outside the range of binary floats.
    number = 10**400
    r = glc.ExactResult({
        "schema_version": 2, "arithmetic": "rational", "computed_order": 1,
        "backend": "ising", "coefficient_encoding": "reduced_fraction",
        "sites_per_cell": 1, "input": {"observable": {"name": "z"},
                                      "expansion": {"kind": "ising"}},
        "series": {"observable_per_site": {
            "known_order": 1, "variable": "lambda", "normalization": "per spin",
            "coefficients": [f"1/{number}", "0"],
        }},
    })
    weighted = r.expectation({"z": number})
    assert weighted.coefficients == (1, 0) and weighted.order == 1
    assert all(isinstance(v, F) for v in weighted.coefficients)
    assert weighted.normalization == "per spin" and weighted.variable == "lambda"
    with pytest.raises(ValueError, match="thermal"):
        r.susceptibility({"z": 1})
    with pytest.raises(KeyError, match="missing"):
        r.expectation({"missing": 0})
    for weight in [True, 1., .5, 1j, None, "1/0", "nan", Decimal("NaN"), Decimal("Infinity")]:
        with pytest.raises(ValueError, match="exact source weights"):
            r.expectation({"z": weight})
        with pytest.raises(ValueError, match="exact source weights"):
            r.susceptibility("z", {"z": weight})
    for invalid in [{}, {("z", 0): 1}]:
        with pytest.raises(ValueError, match="source"):
            r.expectation(invalid)


@enabled
def test_exact_named_source_contractions(tmp_path):
    cell = glc.unit_cell([1])
    cell.add_site([0])
    cell.add_site([.5])
    m = glc.model(cell, spin=.5, field=[0, 0, 2])
    c = glc.high_temperature(m, order=4, arithmetic="rational", symmetry=False)
    c.add_observable("z", glc.spin([0, 0, 1]))
    result = c.run(threads=1)
    path = tmp_path / "sources.json"
    result.save(path)
    for r in (result, glc.Result.load(path)):
        # Two independent spins. Per spin M = tanh(beta)/2 and
        # chi = beta * sech(beta)^2 / 4.
        before = r.to_dict()
        assert r.expectation({"z": 1}).coefficients == (0, F(1, 2), 0, F(-1, 6))
        assert r.susceptibility({"z": 1}).coefficients == (0, F(1, 4), 0, F(-1, 4))
        left, right = {"z": F(-2, 3)}, {"z": Decimal("0.25")}
        moment = r.expectation(left, per="cell")
        assert moment.coefficients == (0, F(-2, 3), 0, F(2, 9))
        assert moment.normalization == r.expectation("z", per="cell").normalization
        assert r.susceptibility(left).coefficients == (0, F(1, 9), 0, F(-1, 9))
        assert r.susceptibility(left, right, per="cell").coefficients == (0, F(-1, 12), 0, F(1, 12))
        assert r.susceptibility({"z": "-2/3"}, "z").coefficients == (0, F(-1, 6), 0, F(1, 6))
        assert r.susceptibility({"z": 0}).coefficients == (0,)*4
        tensor = r.susceptibility_tensor(["z", left])
        assert tensor[0][1].coefficients == tensor[1][0].coefficients
        assert tensor[0][1].coefficients == (0, F(-1, 6), 0, F(1, 6))
        for s in (moment, *tensor[0], *tensor[1]):
            assert isinstance(s, glc.ExactSeries)
            assert (s.order, s.variable, s.log_offset) == (3, "beta", None)
            assert all(isinstance(v, F) for v in s.coefficients)
        assert r.to_dict() == before


@enabled
@pytest.mark.parametrize("order,selection_rules", [(2, False), (4, True), (4, False)])
def test_xx_subpaths_in_a_field(order, selection_rules):
    # The log Z variance per site is 2*(1/2) from the bonds and 1/4 from Sz.
    # A path with two bonds has zero connected beta^2 coefficient, but its
    # finite trace still contains the two one-bond contributions.
    cell = glc.unit_cell([1, 0], [0, 1])
    cell.add_site([0, 0])
    m = glc.model(cell, spin=.5, field=[0, 0, 1])
    m.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

    def run(arithmetic="rational", **limits):
        return glc.high_temperature(m, order=order, arithmetic=arithmetic,
                                    limits=dict(selection_rules=selection_rules, **limits)).run(threads=1)

    fast = run()
    trace = run(thermal_half_powers=False, exact_kernel="gmp")
    assert fast["xx_path_kernels"] > 0 and trace["xx_path_kernels"] == 0
    assert fast["series"] == trace["series"]
    name = "log_partition_per_site"
    expected = (0, F(5, 8), 0, F(-29, 192))[:order]
    assert fast.series(name).coefficients[1:] == expected
    assert run("floating").series(name).coefficients[1:] == pytest.approx([float(v) for v in expected])


@enabled
def test_path_and_mapping(tmp_path):
    path = tmp_path / "case.json"
    p = model()
    path.write_text(json.dumps(p).replace('"6/5"', "1.2000").replace('"1/5"', "2.0e-1"))
    a = glc.run(path, arithmetic="rational", order=6, threads=1)
    assert a["input"]["expansion"]["order"] == 6
    p["model"]["bonds"][0]["J"][0][0] = F(6, 5)
    p["model"]["bonds"][0]["J"][1][1] = Decimal("0.2")
    b = glc.run(p, arithmetic="rational", order=6)
    assert a["series"] == b["series"] == glc.run(a["input"])["series"]
    assert p["expansion"]["order"] == 4
    b.save(path)
    assert glc.Result.load(path).to_dict() == b.to_dict()
    p["model"]["bonds"][0]["J"][0][0] = 1.2
    with pytest.raises(ValueError, match=r"model\.bonds\[0\]\.J\[0\]\[0\]"):
        glc.run(p, arithmetic="rational")
    p["model"]["bonds"][0]["J"][0][0] = 2**90
    assert glc.run(p, arithmetic="rational")["input"]["model"]["bonds"][0]["J"][0][0] == str(2**90)


@enabled
def test_thermal():
    cfg = {"model": {"sites": [{}, {}]}, "expansion": {"kind": "high_temperature", "order": 4}}
    r = glc.run(cfg, arithmetic="rational")
    entropy = r.series("entropy_over_kB_per_site")
    assert entropy.log_offset == (4, F(1, 2))
    assert entropy.to_numeric().coefficients[0] == pytest.approx(0.6931471805599453)
    assert r.series("energy_per_site").order == 3


@enabled
def test_progress_exceptions_and_example():
    def stop(size, count):
        raise RuntimeError("cancel from progress")

    with pytest.raises(RuntimeError, match="cancel from progress"):
        glc.run(model(), arithmetic="rational", progress=stop)
    cfg = glc.load_example("neel_square_sites", arithmetic="rational")
    for key in ["excitations", "evaluate_at", "momenta"]:
        del cfg["expansion"][key]
    r = glc.run(cfg, order=4, threads=1, symmetry=False)
    assert r.series("energy_per_site").coefficients[-1] == F(1, 1080)


@enabled
def test_mixed_sublattice_sources():
    import math
    import random

    def diag(x, y, z):
        return [[x, 0, 0], [0, y, 0], [0, 0, z]]

    r = random.Random(73)
    count = 0
    for i in range(12):
        p = {
            "model": {
                "sites": [{"g": diag(2, 1, 1)}, {"onsite": [[2, 1], [1, -1]]}],
                "field": [1, 0, -1],
                "bonds": [
                    {"a": 0, "b": 1, "delta": [k], "J": diag(*(r.randint(-2, 2) for _ in range(3)))}
                    for k in [0, 1]
                ],
            },
            "expansion": {"kind": "high_temperature", "order": 5},
            "limits": {"threads": 1, "max_states": 1024},
            "observable": {"kind": "moment", "weights": [1, -1], "direction": [2, 0, 1]}
            if i % 2
            else {"kind": "bond", "bond_indices": [0, 1], "tensor": diag(1, 2, 3)},
        }
        exact = glc.run(p, arithmetic="rational")
        floating = glc.run(p)
        p["limits"].update(
            exact_kernel="gmp",
            thermal_half_powers=False,
            selection_rules=False,
            kernel_cache_bytes=0,
        )
        full = glc.run(p, arithmetic="rational")
        assert exact["series"] == full["series"]
        for name in exact.series_names:
            x = exact.series(name).to_numeric().coefficients
            y = floating.series(name).coefficients
            assert len(x) == len(y) and all(
                math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12) for a, b in zip(x, y)
            ), (i, name, x, y)
            count += len(x)
    assert count == 792


@enabled
def test_exact_hopping(tmp_path):
    cfg = glc.load_example("neel_square_sites", arithmetic="rational")
    result = glc.run(cfg, order=6, threads=1)
    path = tmp_path / "bands.json"
    result.save(path)
    copy = glc.Result.load(path)
    assert copy.hopping == result.hopping
    assert copy.hopping[0, 0, (0, 0, 0)][0] == 2
    q = [F(1, 2), F(1, 2), 0]
    band = copy.band_series(q)
    assert isinstance(band, glc.ExactSeries)
    assert band.coefficients[4] == F(-43, 432)
    formal, = copy.band_branches([q], direction=[F(1,2),0,0])[0]["branches"]
    assert formal["multiplicity"] == 2
    branch, = copy.branches(q, direction=[F(1,2),0,0])
    assert branch == formal and branch.multiplicity == 2
    assert copy.spectrum([q], at=.5)[0].levels[0].multiplicity == 2
    assert formal["energy"] == pytest.approx([float(c) for c in band.coefficients])
    assert formal["slope"] == pytest.approx([0]*7, abs=1e-12)
    assert list(map(str, band.coefficients)) == copy["bands"][1]["series"]["coefficients"]
    assert copy.spectrum([q], at=0.5, order=2)[0]["energies"] == pytest.approx([2 + 1 / 12] * 2)
    with pytest.raises(ValueError, match="cosine"):
        copy.band_series([F(1, 5), 0, 0])
    assert len(copy.spectrum([[F(1, 5), 0, 0]])[0]["energies"]) == 2
    with pytest.raises(ValueError, match="exceeds"):
        copy.spectrum([q], order=8)
    for change, message in [
        (lambda h: h.append(h[0]), "duplicate"),
        (lambda h: h[0]["coefficients"].pop(), "order"),
        (lambda h: h[0]["coefficients"].__setitem__(0, "9"), "reciprocal"),
        (lambda h: h[0]["coefficients"].__setitem__(0, "2/4"), "canonical"),
    ]:
        bad = copy.to_dict()
        change(bad["hopping"])
        with pytest.raises(ValueError, match=message):
            glc.ExactResult(bad)

    p = model()
    p["expansion"]["excitations"] = True
    multi = glc.run(p, arithmetic="rational")
    with pytest.raises(ValueError, match="coupled"):
        multi.band_series([0])
    assert multi.spectrum([[0]])[0]["energies"] == pytest.approx(multi["bands"][0]["energies"])


def test_read_exact_band_without_solver():
    data = {
        "schema_version": 2,
        "arithmetic": "rational",
        "coefficient_encoding": "reduced_fraction",
        "input": {"model": {"sites": [{}]}},
        "computed_order": 1,
        "backend": "ising",
        "series": {},
        "sites_per_cell": 1,
        "excitation_flavors": [{"index": 0, "site_index": 0, "local_level": 1}],
        "hopping": [
            {
                "a": 0,
                "b": 0,
                "delta": [i, 0, 0],
                "known_order": 1,
                "coefficients": ["1", "0"] if i == 0 else ["0", "1/2"],
            }
            for i in range(-1, 2)
        ],
    }
    r = glc.ExactResult(data)
    assert r.hopping[0, 0, (1, 0, 0)] == (F(0), F(1, 2))
    assert isinstance(r.hopping[0, 0, (1, 0, 0)][1], F)
    assert r.band_series([F(1, 3)]).coefficients == (1, F(-1, 2))
    assert r.spectrum([[0.5]], at=0.4)[0]["energies"] == pytest.approx([0.6])


@enabled
def test_mixed_axis_one_particle():
    # Dimerized chain in a staggered longitudinal field. Odd virtual states,
    # unequal local costs and translated inter-flavor hopping are all present.
    cfg = {
        "model": {
            "sites": [
                {"g": [[1, 0, 0], [0, 1, 0], [0, 0, 2]]},
                {"g": [[1, 0, 0], [0, 1, 0], [0, 0, -1]]},
            ],
            "field": [0, 0, 4],
            "bonds": [
                {"a": 0, "b": 1, "delta": [0], "J": [[2, 0, 0], [0, 1, 0], [0, 0, 1]]},
                {"a": 0, "b": 1, "delta": [1], "J": [[1, 0, 0], [0, 3, 0], [0, 0, 2]]},
            ],
        },
        "expansion": {
            "kind": "ising",
            "algorithm": "sites",
            "reference_axes": [[0, 0, 1], [0, 0, -1]],
            "order": 6,
            "excitations": True,
        },
        "limits": {"max_states": 256},
    }
    fast = glc.run(cfg, arithmetic="rational")
    numeric = glc.run(cfg)
    points = [[0], [0.19], [0.33], [0.5]]
    for order in (1, 3, 6):
        for a, b in zip(
            fast.spectrum(points, at=0.7, order=order),
            numeric.spectrum(points, at=0.7, order=order),
            strict=True,
        ):
            assert a["energies"] == pytest.approx(b["energies"], abs=1e-12, rel=1e-12)
    cfg["limits"].update(selection_rules=False, kernel_cache_bytes=0, compact_states=False)
    brute = glc.run(cfg, arithmetic="rational")
    assert fast.hopping == brute.hopping
    assert fast["series"] == brute["series"]


@enabled
def test_nonzero_trace_source_leaf():
    # A single onsite identity must survive the trace-based prefix screen.
    cfg = {
        "model": {"sites": [{}]},
        "expansion": {"kind": "high_temperature", "order": 5},
        "observable": {"kind": "onsite", "matrices": [[[2, 0], [0, 2]]]},
    }
    r = glc.run(cfg, arithmetic="rational")
    assert r.series("observable_per_site").coefficients == (2, 0, 0, 0, 0)
    assert not any(r.series("susceptibility_per_site").coefficients)


def test_archived_order14_square_dispersion():
    # Exercise the full saved result even on a build without GMP.
    root = Path(__file__).resolve().parents[1]
    r = glc.Result.load(root / "tests/fixtures/exact-neel-14.json")
    ref = json.loads((root / "tests/fixtures/neel-magnon.json").read_text())
    assert r.order == 14 and len(r.hopping) == 450
    for q, key in [
        ([0, 0], "pi_pi"),
        ([F(1, 2), F(1, 2)], "pi_0"),
        ([F(1, 2), 0], "half_pi_half_pi"),
    ]:
        v = r.band_series(q).coefficients
        assert not any(v[1::2])
        assert all(
            abs(x - F(y)) < F(1, 10**9)
            for x, y in zip(v[::2], ref["coefficients"][key], strict=True)
        )
    assert r.spectrum([[0.5, 0]], at=1)[0]["energies"] == pytest.approx([2.3863936115905435] * 2)
