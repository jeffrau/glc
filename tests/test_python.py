"""Integration checks for the public native Python interface."""
import copy
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time

import pytest
import glc

ROOT = Path(__file__).resolve().parents[1]
CLI = Path(os.environ.get("GLC_TEST_BINARY", ROOT / "build/python-interface/glc"))


def test_examples_use_fixed_inputs():
    """Edit the parameters in an example and run it from the repository root."""
    scripts = list((ROOT / "examples/python").glob("*.py"))
    assert scripts
    for path in scripts + list((ROOT / "docs").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")
        for token in ("argparse", "sys.argv", "__file__", "pathlib", "os.path"):
            assert token not in source, f"{path.name}: keep example inputs explicit, remove {token}"


@pytest.mark.parametrize("options", [
    {}, {"backend": "local"},
    pytest.param({"arithmetic": "rational"},
                 marks=pytest.mark.skipif(not glc.has_exact, reason="GMP disabled")),
])
def test_named_thermodynamics(options, tmp_path):
    cell = glc.unit_cell([1])
    cell.add_site([0])
    cell.add_site([.5])
    model = glc.model(cell, spin=.5)
    model.add_exchange(glc.neighbours(cell), 1)
    r = glc.high_temperature(model, order=3, symmetry=False, **options).run(threads=1)
    path = tmp_path / "thermal.json"
    r.save(path)
    for result in (r, glc.Result.load(path)):
        assert result.energy.order == 2
        assert result.heat_capacity().coefficients[2] == pytest.approx(3/16)
        for read, key in [(result.heat_capacity, "heat_capacity_over_kB"),
                          (result.entropy, "entropy_over_kB"),
                          (result.log_partition, "log_partition")]:
            assert read().name == key + "_per_site"
            with pytest.raises(ValueError, match="site.*cell"):
                read(per="block")
            for per in ("site", "cell"):
                series = read(per=per)
                saved = result.series(f"{key}_per_{per}")
                assert series.name == saved.name
                assert series.variable == "beta" and series.order == 3
                assert series.normalization == saved.normalization
                assert series.coefficients == saved.coefficients
                if isinstance(result, glc.ExactResult):
                    assert isinstance(series, glc.ExactSeries)
                    assert series.log_offset == saved.log_offset
                    assert isinstance(series.coefficients[2], Fraction)
        assert result.heat_capacity(per="cell").coefficients[2] == pytest.approx(3/8)
        if isinstance(result, glc.ExactResult):
            assert result.entropy().log_offset == result.log_partition().log_offset
            assert result.entropy(per="cell").to_numeric().coefficients[0] == pytest.approx(math.log(4))


def test_no_thermal_series_at_zero_temperature():
    r = glc.run(glc.load_example("tfim_chain"), order=2, threads=1, symmetry=False)
    for read in (r.heat_capacity, r.entropy, r.log_partition):
        with pytest.raises(ValueError, match="no saved"):
            read()


def test_describe_uses_only_metadata(monkeypatch, tmp_path):
    cell = glc.unit_cell([1])
    cell.add_site([0])
    m = glc.model(cell, spin=.5)
    m.add_exchange(glc.neighbours(cell), 1)
    calc = glc.high_temperature(m, order=4)
    calc.add_observable(glc.cartesian_moments())
    live = calc.run(threads=1)
    path = tmp_path / "thermal.json"
    live.save(path)
    saved = glc.Result.load(path)
    before = live.to_dict()

    def forbidden(*args, **kwargs):
        pytest.fail("describe must not run a solver or unpack any series")

    monkeypatch.setattr(glc.Result, "series", forbidden)
    monkeypatch.setattr(glc._native, "thermal_covariance_json", forbidden)
    monkeypatch.setattr(glc._native, "run_json", forbidden)
    for r in (live, saved):
        description = r.describe()
        assert "high_temperature" in description and "floating" in description
        assert "beta order 3: energy_per_cell" in description
        assert "beta order 4: entropy_over_kB_per_cell" in description
        assert "observables: Mx, My, Mz" in description
        assert "expectation, susceptibility" in description
        assert "equal-time channels" not in description
        assert r.to_dict() == before
    assert "extra calculation" in live.describe()
    assert "extra calculation" not in saved.describe()


def test_result_coefficients_hex(tmp_path):
    cell = glc.unit_cell([1])
    cell.add_site([0])
    m = glc.model(cell, spin=0.5)
    m.add_exchange(glc.neighbours(cell), 1)
    result = glc.high_temperature(m, order=4, symmetry=False).run(threads=1)
    values = result.coefficients_hex
    assert tuple(values) == result.series_names
    assert len(values["energy_per_site"]) == 4
    assert len(values["heat_capacity_over_kB_per_site"]) == 5
    for name, row in values.items():
        assert row == result.series(name).coefficients_hex
        assert tuple(map(float.fromhex, row)) == result.series(name).coefficients
    path = tmp_path / "thermal.json"
    result.save(path)
    assert glc.Result.load(path).coefficients_hex == values
    values.clear()
    assert result.coefficients_hex["energy_per_site"] == result.energy.coefficients_hex


def same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            if k == "phases" and "axes" in a:
                # Each integer trace pass reports its own wall times.
                assert a[k].keys() == b[k].keys()
                assert all(v >= 0 for times in (a[k], b[k]) for v in times.values())
            elif k != "phase_seconds":
                same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x,y in zip(a,b): same(x,y)
    elif isinstance(a, (int,float)) and not isinstance(a, bool):
        assert a == pytest.approx(b, rel=2e-12, abs=2e-12)
    else:
        assert a == b


@pytest.mark.parametrize("name", [
    "anisotropic_chain", "heisenberg_square_spin_one", "tfim_square_ordered",
    "kitaev_111", "heisenberg_compass_square_spin_one", "neel_square_sites",
    "tfim_chain_bond_dynamics", "spin_one_multilevel",
])
def test_cli_parity(name, tmp_path):
    cfg = glc.load_example(name)
    cfg["expansion"]["order"] = 4
    cfg.setdefault("limits", {})["threads"] = 1
    if not glc.has_spglib:
        cfg.setdefault("symmetry", {})["enabled"] = False
    original = copy.deepcopy(cfg)
    result = glc.run(cfg)
    assert cfg == original
    path = tmp_path / "input.json"
    path.write_text(json.dumps(glc.native_input(cfg)))
    cli = subprocess.run([CLI, "run", path], capture_output=True, check=True, text=True)
    same(result.to_dict(), json.loads(cli.stdout))
    result.save(tmp_path / "result.json")
    same(result.to_dict(), glc.Result.load(tmp_path / "result.json").to_dict())
    for key in result.series_names:
        assert result.series(key).order == result["series"][key]["known_order"]
    if "hopping" in result:
        points = result.spectrum([p["q"] for p in result["bands"]], at=result["bands"][0]["lambda"])
        for point, old in zip(points, result["bands"]):
            same(point["energies"], old["energies"])
            if "series" in old: same(point["series"], old["series"])
        if "dynamics" in result:
            for point, old in zip(points, result["dynamics"]["momenta"]):
                same(point["band_tensors"], old["band_tensors"])
                same(point["total_tensor_series"], old["total_tensor_series"])
                same(point["degenerate_groups"], old["degenerate_groups"])


def test_site_certificate_policy():
    cfg = glc.load_example("heisenberg_compass_square_spin_one")
    cfg["limits"]["require_site_certificate"] = True
    proved = glc.run(cfg, order=4, threads=1, symmetry=False)
    assert proved["reference_screening"]["certified_clusters"] > 0
    assert proved["reference_screening"]["full_diagonal_clusters"] == 0
    for key in ["site_graphs", "compact_states", "reference_certificate"]:
        bad = copy.deepcopy(cfg)
        bad["limits"][key] = False
        with pytest.raises(ValueError, match="require_site_certificate"):
            glc.run(bad, order=3, threads=1, symmetry=False)
    cfg["observable"] = {"kind": "spin", "direction": [0, 0, 1]}
    with pytest.raises(ValueError, match="diagonal observable"):
        glc.run(cfg, order=3, threads=1, symmetry=False)
    for name in ["heisenberg_square", "tfim_square_ordered", "spin_one_multilevel",
                 "tfim_chain_bond_dynamics"]:
        bad = glc.load_example(name)
        bad.setdefault("limits", {})["require_site_certificate"] = True
        with pytest.raises(ValueError, match="require_site_certificate"):
            glc.run(bad, order=3, threads=1, symmetry=False)


@pytest.mark.parametrize("spin", [50, 100])
def test_large_spin_site_level_bound(spin, tmp_path):
    cfg = glc.load_example("heisenberg_compass_square_spin_one")
    cfg["limits"].update(require_site_certificate=True, site_level_bound=True, max_states=4**5)
    cfg["model"]["sites"][0]["spin"] = spin
    d = glc.run(cfg, order=4, threads=1, symmetry=False)
    assert d["site_level_bound"] == dict(physical_twice_spin=2*spin, max_indexed_level=3,
                                         full_multiplet_screen=True)
    assert d["reference_screening"]["full_diagonal_clusters"] == 0
    assert d["bands"][0]["series"]["coefficients"][:2] == pytest.approx(
        [6*spin/math.sqrt(2), -5*spin/math.sqrt(2)])
    path = tmp_path / "bounded.json"
    d.save(path)
    loaded = glc.Result.load(path)
    q = d["bands"][0]["q"]
    band = loaded.band_series(q)
    assert band.coefficients == pytest.approx(d["bands"][0]["series"]["coefficients"])
    branch = loaded.band_branches([q])[0]["branches"][0]
    assert branch["energy"] == pytest.approx(band.coefficients)
    assert loaded.spectrum([q], at=.3)[0]["energies"][0] == pytest.approx(band(.3))
    for option in ["field", "exchange", "axis", "certificate", "observable", "frustration"]:
        bad = copy.deepcopy(cfg)
        if option == "field":
            bad["model"]["field"] = [0, 0, 1e-18]
        elif option == "exchange":
            bad["model"]["bonds"][0]["J"][0][1] = 1e-18
        elif option == "axis":
            bad["expansion"]["reference_axes"] = [[0.6, 0.8, 0]]
        elif option == "certificate":
            bad["limits"]["require_site_certificate"] = False
        elif option == "observable":
            bad["observable"] = {"kind": "spin"}
        else:
            bad["model"]["bonds"][0]["J"][0][0] = 0.1
        with pytest.raises(ValueError, match="site_level_bound"):
            glc.run(bad, order=4, threads=1, symmetry=False)


def test_saved_truncation_matches_recalculation():
    config = glc.load_example("tfim_chain_dynamics")
    high, low = glc.run(config, order=6), glc.run(config, order=4)
    path = [[0,0,0], [.123,0,0], [.5,0,0]]
    same(high.spectrum(path, at=.3, order=4), low.spectrum(path, at=.3))
    gap = high.band_series([.123,0,0])
    assert gap(.3) == pytest.approx(high.spectrum([[.123,0,0]], at=.3)[0]["energies"][0])
    with pytest.raises(ValueError): high.spectrum(path, order=8)
    malformed = high.to_dict()
    malformed["hopping"][0]["a"] = 999
    with pytest.raises(ValueError): glc.Result(malformed).spectrum(path)


def test_series_shift_preserves_known_coefficients_and_order():
    assert glc.Series([0, 2e-12, 3e-12]).shifted(-1).coefficients == (2e-12, 3e-12)
    s = glc.Series([5e-13, -2., 0.], variable="beta")
    shifted = s.shifted(2)
    assert shifted.coefficients == (0., 0., *s.coefficients)
    restored = shifted.shifted(-2)
    assert restored.coefficients == s.coefficients
    assert restored.order == s.order and restored.variable == s.variable


@pytest.mark.parametrize("leading", [(5e-13,), (-1e-17,), (0., 1e-12), (-0., math.ulp(0.))])
def test_negative_shift_requires_exact_zeros(leading):
    s = glc.Series([*leading, 2e-12, 3e-12])
    with pytest.raises(ValueError, match="negative shift would discard a nonzero coefficient"):
        s.shifted(-len(leading))


def test_series_rejects_nan_before_shifting():
    with pytest.raises(ValueError, match="finite"):
        glc.Series([math.nan, 2., 3.])


def test_series_and_extrapolation():
    s = glc.Series([1,1,1,1,1], variable="beta")
    assert s.order == 4
    assert s.derivative().order == 3
    assert s.truncate(2).coefficients == (1,1,1)
    assert (s * (1-glc.Series([0,1,0,0,0], variable="beta"))).coefficients == (1,0,0,0,0)
    assert (s + 2).coefficients == (3,1,1,1,1)
    assert (1 / s).coefficients == (1,-1,0,0,0)
    assert s.evaluate([0,.1]) == pytest.approx([1,1.1111])
    assert s.pade(0,1).evaluate(.2) == pytest.approx(1.25)
    assert s.dlog_pade(0,1).evaluate(.2) == pytest.approx(1.25)
    assert s.differential_approximant(1,0,0).evaluate(.2) == pytest.approx(1.25, rel=1e-9)
    origin = glc.Series([0,0,1,1,1,1,1]).dlog_pade(0,1)
    assert origin.origin_power == 2
    assert origin.evaluate(.2) == pytest.approx(11.25)
    assert all(not fit.get("eligible", False) for fit in s.pade_table(at=1.5)["approximants"])
    with pytest.raises(ValueError): s.truncate(5)
    with pytest.raises(ValueError): s.pade(-1,1)
    with pytest.raises(ValueError): glc.Series([])
    with pytest.raises(ValueError): glc.Series([math.nan])
    with pytest.raises(ValueError): s + glc.Series([1,1])


def mixed_parity_ladder(zz=0, xz=1, xx=0):
    cell = glc.unit_cell([1])
    a, b = cell.add_site([0, 0]), cell.add_site([0, 1])
    m = glc.model(cell, spin=.5, field=[0, 0, 1])
    for site in (a, b):
        m.add_exchange(site, site, [1], [[1, 0, 0], [0, 0, 0], [0, 0, zz]])
    m.add_exchange(a, b, [0], [[xx, 0, xz], [0, 0, 0], [xz, 0, 0]])
    return m


@pytest.mark.parametrize("couplings, expected", [
    ((0, 1, 0), [2, 1, 1/4, -3/2, 109/192, -9/16]),
    ((.3, .7, .4), [2, 2/5, 53/400, -93/160, 25717/1920000, -14878399/28800000]),
])
@pytest.mark.parametrize("order", [4, 5])
def test_ladder_hopping_method(couplings, expected, order):
    # Exact perturbation theory on periodic six- and seven-rung ladders,
    # tracing the k=0 doublet and subtracting twice the vacuum energy.
    # Mixing bases used to change the fourth coefficient at cutoff five.
    m = mixed_parity_ladder(*couplings)
    results = []
    for limits in ({}, {"parity_bloch": False}, {"projective_bloch": False}):
        calc = glc.high_field(m, order=order, limits=limits)
        calc.add_excitations()
        r = calc.run(threads=1)
        results.append(r)
        trace = [sum(c[n] for (a, b, _), c in r.hopping.items() if a == b)
                 for n in range(order + 1)]
        assert trace == pytest.approx(expected[:order+1], rel=0, abs=1e-12)
    projective, unitary, fallback = results
    assert fallback["excitation_method"] == unitary["excitation_method"] == "unitary"
    assert fallback.hopping == unitary.hopping
    # Different valid conventions may rotate the hopping matrix. Compare
    # the band series themselves at a generic wave vector.
    for a, b in zip(projective.branches([.173]), fallback.branches([.173]), strict=True):
        assert a.multiplicity == b.multiplicity
        assert a.energy.coefficients == pytest.approx(b.energy.coefficients, rel=0, abs=1e-11)


@pytest.mark.parametrize("options", [
    {}, {"compact_states": False}, {"site_graphs": False},
    {"sector_blocks": False, "kernel_cache_bytes": 0},
])
def test_site_hopping_method(options):
    # With no diagonal interactions this Ising reference has the same H0.
    calc = glc.ising(mixed_parity_ladder(), axes=[[0, 0, 1]]*2, algorithm="sites",
                     order=4, limits=dict(options, projective_bloch=False))
    calc.add_excitations()
    r = calc.run(threads=1)
    assert r["excitation_method"] == "unitary"
    assert sum(c[4] for (a, b, _), c in r.hopping.items() if a == b) == pytest.approx(109/192)


@pytest.mark.parametrize("spins", [(.5, 1), (1, .5)])
def test_hopping_parity_in_prepared_basis(spins):
    # The first local dimension sets the stride. Sy Sx changes the total
    # level by zero or two even for unequal spins and imaginary entries.
    m = glc.model(field=[0, 0, 1])
    a, b = (m.add_spin(s) for s in spins)
    m.add_exchange(a, b, [0], [[0, 0, 0], [1, 0, 0], [0, 0, 0]])
    def solve(**options):
        c = glc.high_field(m, order=3, limits=options, reference_fields=[[0, 0, 1]]*2)
        c.add_excitations()
        return c.run(threads=1)
    fast = solve(projective_bloch=False, max_local_workspace_bytes=1)
    assert fast["excitation_method"] == "parity Bloch"
    assert fast.hopping == solve().hopping
    assert solve(projective_bloch=False, sector_blocks=False)["excitation_method"] == "unitary"
    # Even a tiny onsite term breaks parity. A threshold on the exchange
    # scale, or testing bond terms alone, would select the wrong method.
    m.set_field(a, [1e-22, 0, 1])
    mixed = solve(projective_bloch=False)
    assert mixed["excitation_method"] == "unitary"
    assert mixed.hopping == solve(parity_bloch=False).hopping


@pytest.mark.parametrize("second_axis, method", [
    ([0, 0, 1], "unitary"), ([1, 0, 0], "parity Bloch"),
])
def test_hopping_parity_follows_local_fields(second_axis, method):
    # XZ flips one level for parallel z fields and two for z and x fields.
    m = glc.model()
    a = m.add_spin(.5, field=[0, 0, 1])
    b = m.add_spin(.5, field=second_axis)
    m.add_exchange(a, b, [0], [[0, 0, 1], [0, 0, 0], [0, 0, 0]])
    c = glc.high_field(m, order=3, limits={"projective_bloch": False})
    c.add_excitations()
    assert c.run()["excitation_method"] == method


def test_numerical_hopping(tmp_path):
    # Two different excitations on a single site. The imaginary matrix
    # element distinguishes the row and column and fixes the sign of delta.
    model = glc.Model()
    site = model.add_local([[0,0,0], [0,1,0], [0,0,2.4]], {
        "X": [[0,1,0], [1,0,0], [0,0,0]],
        "Y": [[0,0,-1j], [0,0,0], [1j,0,0]],
    })
    model.add_product(site, "X", site, "Y", [1], 0.25)
    result = glc.run(model.request(order=2, excitation_levels="all"))
    hops = result.hopping
    assert hops[0, 1, (1, 0, 0)] == (0j, -0.25j, 0j)
    assert hops[1, 0, (-1, 0, 0)] == (0j, 0.25j, 0j)
    assert hops[1, 1, (0, 0, 0)][0] == 2.4
    assert all(type(z) is complex for c in hops.values() for z in c)
    path = tmp_path / "local.json"
    result.save(path)
    loaded = glc.Result.load(path)
    assert loaded.hopping == hops
    hops.clear()
    assert result.hopping == loaded.hopping and result.hopping
    assert glc.Result({"computed_order": 0, "series": {}}).hopping == {}

    for change in (lambda rows: rows.append(rows[0]),
                   lambda rows: rows[0].update(a=2),
                   lambda rows: rows[0].update(delta=[1.5, 0, 0]),
                   lambda rows: rows[0]["coefficients"].pop(),
                   lambda rows: rows[0]["coefficients"][0].pop(),
                   lambda rows: rows[0].update(known_order=1),
                   lambda rows: rows[0]["coefficients"][0].append(2),
                   lambda rows: rows[0]["coefficients"][0].__setitem__(0, math.inf)):
        bad = result.to_dict()
        change(bad["hopping"])
        with pytest.raises(ValueError):
            _ = glc.Result(bad).hopping


def test_pade_residue():
    # f'/f = (1 + 2x + 2x^2)/(1 + x^2). Both conjugate poles are needed.
    series = glc.Series([1, 1, 1.5, 1.5, 7/8, 19/40])
    table = series.pade_table(dlog=True, at=1, max_degree=7)
    row = next(r for r in table["approximants"] if r["m"] == r["n"] == 2)
    fit = series.dlog_pade(2, 2)
    for pole in row["poles"]:
        z = complex(*pole)
        assert abs(z.imag) == pytest.approx(1)
        expected = 1 + 0.5j if z.imag > 0 else 1 - 0.5j
        assert glc.pade_residue(row, pole) == pytest.approx(expected)
        assert glc.pade_residue(fit, z) == pytest.approx(expected)
    assert glc.pade_residue(glc.pade([1, 1], 0, 1), 1) == -1
    origin = glc.dlog_pade([0, 0, 1, 1, 1], 0, 1)
    assert glc.pade_residue(origin, 0) == 2
    assert glc.pade_residue(origin, 1) == -1
    repeated = glc.pade([1, 2, 3], 0, 2)
    for pole in repeated.poles:
        with pytest.raises(ValueError, match="multiple"):
            glc.pade_residue(repeated, pole)
    with pytest.raises(ValueError, match="finite"):
        glc.pade_residue(fit, math.inf)
    with pytest.raises(ValueError, match="root"):
        glc.pade_residue(fit, 1)
    with pytest.raises(ValueError, match="no fitted"):
        glc.pade_residue({"status": "rejected"}, 1)


@pytest.mark.parametrize("coeffs, at", [
    ([1, 1, 1, 1], 0.25),  # 1/(1-x)
    ([1, 1, 1, 1], 1),     # integration crosses a singularity
    ([1, 0, 0, 0], 0.25),  # nonunique fit
    ([1, -2, 4, 3, -2, 5, 2, 0], 0.125),
])
def test_ida_table_cli(tmp_path, coeffs, at):
    path = tmp_path / "series.json"
    path.write_text(json.dumps({"series": {"test": {"coefficients": coeffs}}}))
    cli = json.loads(subprocess.check_output(
        [CLI, "ida-table", path, "--series", "test", "--at", str(at), "--max-degree", "3"]))
    table = glc.Series(coeffs, name="test").ida_table(at=at, max_degree=3)
    same(table, cli)
    same(glc.ida_table(coeffs, at=at), dict(table, series=""))
    for row in table["approximants"]:
        assert row["p_degree"] + row["q_degree"] + row["r_degree"] == len(coeffs) - 3
    if len(coeffs) == 4:
        row, = table["approximants"]
        if at == 1 or coeffs[1] == 0:
            assert row["status"] == "rejected" and row["reason"]
        else:
            assert row["status"] == "accepted" and row["value"] == pytest.approx(4/3)


def test_ida_double_overflow_is_rejected():
    s = glc.Series([1.8, -1., 0.24105604540387154, -2.6239753566741912,
                    8.179709214964008, -4.273912011487009, -22.35893396433879,
                    35.87233594962959, 51.13354232445305])
    rows = s.ida_table(at=1, max_degree=3)["approximants"]
    bad, = [r for r in rows if (r["p_degree"], r["q_degree"], r["r_degree"]) == (1, 3, 2)]
    assert bad["status"] == "rejected" and bad["reason"] and "value" not in bad
    accepted = [r["value"] for r in rows if r["status"] == "accepted"]
    assert accepted and all(map(math.isfinite, accepted))
    with pytest.raises((OverflowError, RuntimeError), match="differential"):
        s.differential_approximant(1, 3, 2).evaluate(1)


def test_ida_table_limits():
    assert glc.ida_table([1, 1, 1, 1])["evaluation_point"] == 1
    assert glc.ida_table([1]*7, max_degree=1)["approximants"] == []
    for degree in (0, True, 1.5, 13):
        with pytest.raises(ValueError):
            glc.ida_table([1]*4, max_degree=degree)
    with pytest.raises(ValueError, match="four"):
        glc.ida_table([1, 2, 3])
    with pytest.raises(ValueError, match="finite"):
        glc.ida_table([1]*4, at=math.nan)


def test_pade_table_cli(tmp_path):
    cfg = glc.load_example("heisenberg_square")
    result = glc.run(cfg, order=6, symmetry=glc.has_spglib)
    path = tmp_path / "result.json"; result.save(path)
    name = "heat_capacity_over_kB_per_site"
    command = [CLI, "pade-table", path, "--series", name, "--at", "0.3", "--max-degree", "3"]
    cli = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    python = result.series(name).pade_table(at=.3, max_degree=3)
    assert python["eligible_fits"] == cli["eligible_fits"]
    same(python["eligible_value_range"], cli["eligible_value_range"])
    for x,y in zip(python["approximants"], cli["approximants"]):
        same({k:v for k,v in x.items() if k != "eligible"}, y)


def test_progress_errors_and_override_provenance():
    config = glc.load_example("heisenberg_chain"); original = copy.deepcopy(config)
    events = []
    result = glc.run(config, order=4, threads=1, progress=lambda *event: events.append(event))
    assert events and all(n > 0 and c > 0 for n,c in events)
    assert result["input"]["expansion"]["order"] == 4
    assert config == original
    def fail(*_): raise LookupError("stop from callback")
    with pytest.raises(LookupError, match="stop from callback"):
        glc.run(config, order=4, progress=fail)
    for order in (-1, 2.5, True):
        with pytest.raises(ValueError): glc.run(config, order=order)
    with pytest.raises(ValueError): glc.run(config, threads=0)
    with pytest.raises((ValueError, RuntimeError)): glc.run({})


def test_native_releases_gil():
    # Count Python progress during one native call, after its last enumeration callback.
    ready, stop = threading.Event(), threading.Event()
    count = [0]
    def worker():
        ready.wait()
        while not stop.is_set():
            count[0] += 1
            time.sleep(.001)
    thread = threading.Thread(target=worker); thread.start()
    config = glc.load_example("heisenberg_square")
    last_count = [0]
    def progress(*_):
        ready.set(); last_count[0] = count[0]
    try:
        glc.run(config, order=8, symmetry=glc.has_spglib, progress=progress)
        assert count[0] - last_count[0] >= 5
    finally:
        stop.set(); ready.set(); thread.join()


def test_catalog_and_symmetry():
    assert len(glc.example_names()) >= 27
    config = glc.load_example("neel_square")
    if glc.has_spglib:
        result = glc.symmetry(config)
        assert result["verified_operations"] > 1
    with pytest.raises(ValueError): glc.load_example("../not_an_example")


@pytest.mark.parametrize("alpha", [1, 2])
@pytest.mark.parametrize("shift", [0, 1.25])
def test_entropy_exact_thermodynamics(alpha, shift):
    from fractions import Fraction
    fixture = json.loads((ROOT / "tests/fixtures/entropy_synthetic.json").read_text())[f"alpha{alpha}"]
    coefficients = [float(Fraction(x)) for x in fixture["L_coefficients"]]
    coefficients[1] = -shift
    logz = glc.Series(coefficients, variable="beta")
    entropy = glc.entropy_energy_series(logz)
    assert entropy.order == logz.order
    regularizer = glc.entropy_regularizer(logz, shift-1, alpha)
    assert regularizer.coefficients == pytest.approx([1,-alpha]+[0]*15, abs=2e-10)
    fit = glc.entropy_pade(logz, shift-1, alpha, 1, 0)
    assert [float.fromhex(x) for x in fit.regularizer.numerator_hex] == fit.regularizer.numerator
    assert [float.fromhex(x) for x in fit.regularizer.denominator_hex] == fit.regularizer.denominator
    for y in [-.99, -.8, -.5, -.1, -.001]:
        point = fit.evaluate_energy(shift+y)
        entropy_exact = math.sqrt(1-y*y) if alpha == 1 else ((1+y)**2*(1-2*y))**(1/3)
        temperature = -entropy_exact/y if alpha == 1 else -((1+y)*(1-2*y)**2)**(1/3)/(2*y)
        assert point.entropy == pytest.approx(entropy_exact, rel=1e-11)
        assert point.temperature == pytest.approx(temperature, rel=1e-10)
        assert point.heat_capacity == pytest.approx(alpha*y*y*entropy_exact, rel=1e-11)
    assert fit.low_temperature_amplitude() == pytest.approx(1 if alpha == 1 else 8/3)


def test_series_reversion_and_real_power():
    s = glc.Series([0,1,1,0,0,0,0])
    assert s.reversion().coefficients == (0,1,-1,2,-5,14,-42)
    assert [float.fromhex(x) for x in s.reversion().coefficients_hex] == list(s.reversion().coefficients)
    assert s.compose(s.reversion()).coefficients == (0,1,0,0,0,0,0)
    assert glc.Series([1,1,0,0,0]).power(.5).coefficients == pytest.approx([1,.5,-.125,.0625,-5/128])
    with pytest.raises(ValueError): glc.Series([1,1]).reversion()
    with pytest.raises(ValueError): s.compose(glc.Series([1,1]))


def test_entropy_invalid_inputs_and_domains():
    logz = [1,0,.5,0,-.125]
    for e0,alpha in [(0,1),(-1,0),(-1,-2),(-1,math.nan)]:
        with pytest.raises(ValueError): glc.entropy_pade(logz,e0,alpha,1,0)
    with pytest.raises(ValueError): glc.entropy_energy_series([1,0,0])
    with pytest.raises(ValueError): glc.entropy_pade(logz,-1,.5,1,0)
    with pytest.raises(ValueError): glc.entropy_pade(logz,-1,1,1,0,regularization="unknown")
    fit = glc.entropy_pade(logz,-1,1,1,0)
    for energy in [-1,0,1,math.nan]:
        with pytest.raises(ValueError): fit.evaluate_energy(energy)
    other = glc.entropy_regularizer(logz,-1,1,regularization="fractional")
    assert other.coefficients == pytest.approx([1,-1,0,0,0])


def test_native_precision_survives_python_wrappers():
    # Compare exact native encodings, including bits beyond Python binary64.
    reciprocal = glc.Series([3, 1, 0, 0, 0], variable="z", normalization="unit", name="sample").reciprocal()
    truncated = reciprocal.truncate(3)
    assert truncated.coefficients_hex == reciprocal.coefficients_hex[:4]
    assert truncated.variable == reciprocal.variable
    logz = glc.Series([3, 0, .7, .1, -.02, .003], variable="beta")
    native_entropy = glc._native.entropy_energy_series(logz._series)
    assert glc.entropy_energy_series(logz).coefficients_hex == tuple(native_entropy.coefficients_hex)
    method = glc._native.EntropyRegularization.OriginalPower
    native_regularizer = glc._native.entropy_regularizer(logz._series, -2, 2, method)
    assert glc.entropy_regularizer(logz, -2, 2).coefficients_hex == tuple(native_regularizer.coefficients_hex)


def test_two_particle_chain_and_roundtrip(tmp_path):
    config = glc.load_example("tfim_chain")
    del config["expansion"]["excitations"]
    config["expansion"].update(two_particle=True, order=6, momenta=[])
    result = glc.run(config)
    assert result.two_particle.order == 6
    assert result["compact_states"] is False
    assert result["two_particle"]["workers"] == 1
    assert result["two_particle"]["cluster_count"] == 6
    assert result["two_particle"]["largest_pair_block"] == 21
    pair = (0, 0, (1, 0, 0))
    values = result.two_particle.interaction[pair, pair, (1, 0, 0)]
    assert values == pytest.approx((0, 0, 1/2, 0, -1/8, 0, -5/256), abs=1e-14)
    with pytest.raises(TypeError):
        result.two_particle.interaction[pair, pair, (1, 0, 0)] = ()
    path = tmp_path / "pair.json"
    result.save(path)
    copy = glc.Result.load(path)
    assert copy.two_particle.interaction == result.two_particle.interaction
    assert copy.spectrum([[0.15, 0, 0]], at=.1)[0]["energies"]
    path.write_text(json.dumps(glc.native_input(config)))
    cli = subprocess.run([CLI, "run", path], capture_output=True, check=True, text=True)
    same(result.to_dict(), json.loads(cli.stdout))
    config["expansion"].update(two_particle=False, excitations=True)
    legacy = glc.run(config)
    assert legacy.two_particle is None
    same(result["hopping"], legacy["hopping"])
    same(result["series"], legacy["series"])


def test_two_particle_complex_cell():
    config = glc.load_example("anisotropic_chain")
    config["expansion"].update(order=4, two_particle=True, momenta=[])
    result = glc.run(config, threads=1, symmetry=False)
    pair = result.two_particle
    assert any(d == (0, 0, 0) and a != b for a, b, d in pair.pair_types)
    assert any(abs(z.imag) > 1e-10 for values in pair.interaction.values() for z in values)
    config["expansion"].update(two_particle=False, excitations=True)
    legacy = glc.run(config, threads=1, symmetry=False)
    for q in [[0.0, 0, 0], [.17, 0, 0]]:
        assert result.spectrum([q], at=.2)[0]["energies"] == pytest.approx(
            legacy.spectrum([q], at=.2)[0]["energies"], abs=1e-12)


def test_ising_pair_bound_series(tmp_path):
    import runpy
    configuration = runpy.run_path(str(ROOT/"examples/python/ising_pairs.py"))["configuration"]
    c = configuration()
    r = glc.run(c)
    p = tmp_path/"ising.json"
    r.save(p)
    r = glc.Result.load(p)
    assert r["backend"] == "ising"
    t = r["two_particle"]
    assert t["ising_support"]["closed_boundaries"] == t["cluster_count"]
    assert not t["one_frozen_solves"] and not t["two_frozen_solves"]
    control = glc.run(dict(c, limits=dict(c["limits"], ising_boundary_reuse=False)))
    old = control["two_particle"]
    assert old["one_frozen_solves"] and old["two_frozen_solves"]
    same(r["series"], control["series"])
    same(t["interaction"], old["interaction"])
    assert r["compact_states"] and not t["full_solves"]
    assert t["compact_solves"] == t["kernel_batching"]["evaluated_kernels"]
    s = t["ising_support"]
    assert s["conserving"] == t["compact_solves"] + s["compact_frozen_solves"]
    assert s["compact_frozen_solves"] == t["one_frozen_solves"] + t["two_frozen_solves"]
    assert not s["full_frozen_solves"] and not t["probe_support"]["factorized_solves"]
    q = [[0.], [.173], [.5]]
    formal = r.pair_bound_series(q, cutoff=16, mesh=32)
    direct = r.pair_spectrum(q, cutoff=36, mesh=64, at=.8, frequencies=[4.9, 5.1], eta=.03)
    for (k,), point, spec in zip(q, formal, direct, strict=True):
        t = .6*math.cos(math.pi*k)
        assert point["splitting_order"] == 0 and point["status"] == "resolved"
        pole, = point["shells"][0]["poles"]
        assert pole["status"] == "bound"
        assert pole["energy"] == pytest.approx([5, 0, -t*t, 0, 0], abs=2e-13)
        assert pole["tensor_order"] == 4
        assert [c[0][0][0] for c in pole["tensor"]] == pytest.approx(
            [.25, 0, -.25*t*t, 0, 0], abs=2e-13)
        assert spec["box_energies"][0] == pytest.approx(5-(.8*t)**2, abs=1e-12)
        assert spec["response"]["sum_rule_residual"] < 1e-12
    bad = r.to_dict()
    bad["backend"] = "high_field"
    with pytest.raises(ValueError, match="metadata"):
        glc.Result(bad)
    c["expansion"]["order"] = 0
    c["model"]["bonds"][0].update(delta=[-1], J=[[0, 0, 0], [0, 0, 0], [0, 0, -1]])
    bare = glc.run(c)
    assert bare["two_particle"]["cluster_count"] == 0
    pair = (0, 0, (1, 0, 0))
    assert bare.two_particle.interaction[pair, pair, (0, 0, 0)] == (-1,)
    assert bare.pair_spectrum([[0]], cutoff=6)[0]["box_energies"][0] == 5


def test_named_pair_responses():
    import runpy
    config = runpy.run_path(str(ROOT / "examples/python/ising_pairs.py"))["configuration"]()
    r = glc.run(config)
    probes = {"double": {"B": 2j}, "original": "B"}
    point, = r.pair_spectrum([[0]], cutoff=32, probes=probes)
    raw = json.dumps(point)
    assert point.probes == ("double", "original")
    pole, = point.bound_states
    assert pole.weight("original") == pytest.approx(.16)
    assert pole.weight("double") == pytest.approx(.64)
    assert point.total_weight("original") == pytest.approx(.25)
    assert point.continuum_weight("double") == pytest.approx(.36)
    assert not point.unresolved
    assert json.dumps(point) == raw
    assert glc.pairs.PairSpectrum(json.loads(raw)).bound_states == point.bound_states
    with pytest.raises(KeyError, match="unknown response channel"):
        point.total_weight("B")
    with pytest.raises(ValueError, match="frequencies and eta"):
        point.spectrum("original")
    with pytest.raises(ValueError, match="add_isolated_pair"):
        r.isolated_pair_series()

    formal, = r.pair_bound_series([[0]], order=2, probes=probes)
    state, = formal.bound_states
    assert (state.energy.order, state.energy.variable) == (2, "lambda")
    assert state.weight("double").coefficients == pytest.approx([1, 0, -.36])
    total, = r.pair_weight_series([[0]], probes=probes)
    assert total.probes == formal.probes == point.probes
    rest = total.total_weight("double") - state.weight("double")
    assert rest.coefficients == pytest.approx([0, 0, .36])

    # A short box leaves the exterior line unresolved. It contributes
    # to the total spectrum but cannot be counted as scattering.
    small, = r.pair_spectrum([[0]], cutoff=2, frequencies=[5, 6], eta=.1, probes=probes)
    assert not small.poles and not small.bound_states
    unresolved, = small.unresolved
    assert unresolved.weight("original") > 0
    assert small.continuum_weight("original") + unresolved.weight("original") == pytest.approx(.25)
    scattering = small.spectrum("original", scattering_only=True)
    assert all(0 < s < t for s, t in zip(scattering, small.spectrum("original"), strict=True))
    assert small.spectrum("double", scattering_only=True) == pytest.approx([4*s for s in scattering])
    with pytest.raises(ValueError, match="Boolean"):
        small.spectrum("double", scattering_only="false")

    del config["dynamics"]
    bare = glc.run(config)
    energy, = bare.pair_spectrum([[0]], cutoff=32)
    series, = bare.pair_bound_series([[0]])
    assert energy.bound_states[0].energy == pytest.approx(pole.energy)
    assert series.bound_states[0].energy(1) == pytest.approx(pole.energy)
    for read_weight in (energy.total_weight, energy.continuum_weight, energy.spectrum,
                        energy.bound_states[0].weight, series.bound_states[0].weight):
        with pytest.raises(ValueError, match="add_dynamical_structure_factor"):
            read_weight("B")


def test_pair_in_gap_weights():
    import runpy
    rhombic = runpy.run_path(str(ROOT / "examples/python/particle_grading.py"))["rhombic"]
    with pytest.warns(UserWarning, match="Explicit particle grading"):
        r = glc.run(rhombic(4))
    # The two isolated poles follow a tenfold degenerate scattering group.
    point, = r.pair_spectrum([[0]], cutoff=10, at=.1, frequencies=[6.1], eta=.1)
    assert [p.status for p in point.poles] == ["in_gap", "in_gap"]
    assert not point.bound_states and not point.unresolved
    assert point.levels[0].multiplicity == 10
    assert point.poles[0].candidates[0]["box_index"] == 10
    weight = sum(p.weight("Sz") for p in point.poles)
    assert weight > .01
    assert point.continuum_weight("Sz") + weight == pytest.approx(point.total_weight("Sz"))
    assert point.spectrum("Sz", scattering_only=True)[0] < point.spectrum("Sz")[0]


def test_ising_pair_compact_budget():
    import runpy
    configuration = runpy.run_path(str(ROOT/"examples/python/ising_pairs.py"))["configuration"]
    c = configuration(4)
    # The largest probe support has ten spin halves, hence 1+10+45 rows.
    r = glc.run(dict(c, limits=dict(max_states=56)))
    assert r["two_particle"]["largest_cluster_states"] == 56
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(dict(c, limits=dict(max_states=55)))
    for option in ("compact_states", "reference_certificate"):
        disabled = {option: False}
        with pytest.raises(RuntimeError, match="max_states"):
            glc.run(dict(c, limits=dict(disabled, max_states=56)))
        full = glc.run(dict(c, limits=dict(disabled, max_states=1024)))
        t = full["two_particle"]
        assert not full["compact_states"] and not t["compact_solves"]
        assert t["largest_cluster_states"] == 1024
        assert t["ising_support"]["full_frozen_solves"] == t["one_frozen_solves"] + t["two_frozen_solves"]
        same(r["series"], full["series"])
        for key in ("interaction", "probes", "momenta"):
            same(r["two_particle"][key], t[key])


def test_ising_pair_hidden_levels():
    def isolated(levels, jump=1, order=1, **limits):
        h = [[e if i == j else .12 if abs(i-j) == jump else 0 for j in range(len(levels))]
             for i, e in enumerate(levels)]
        c = dict(model=dict(sites=[dict(twice_spin=len(levels)-1, onsite=h)]),
                 expansion=dict(kind="ising", reference_axes=[[0, 0, 1]], two_particle=True,
                                order=order, momenta=[]), limits=limits)
        return glc.run(c)

    # Grade four can resonate with grade one three steps away, even when
    # the requested series has no virtual rows. Check instability as well.
    with pytest.raises(RuntimeError, match="two-particle resonance in sector 1"):
        isolated([0, 1, 2, 3, 1])
    with pytest.raises(ValueError, match="unstable Ising reference"):
        isolated([0, 1, 2, 3, -1])
    # Overlapping odd and retained intervals, without an actual degeneracy.
    r = isolated([0, 1, 2, 1.5, 4, 3])
    assert r["two_particle"]["full_solves"] == 1 and not r["compact_states"]
    # Equal energies in opposite parities are safe. A jump of four must
    # also disable the usual single-step cap on local levels.
    r = isolated([0, 1, 2, 2, 4], jump=2, max_states=3)
    assert r["two_particle"]["ising_support"]["parity"] == 1
    levels = list(range(9))
    r = isolated(levels, jump=4, order=2, max_states=6)
    full = isolated(levels, jump=4, order=2, compact_states=False)
    assert r["two_particle"]["largest_cluster_states"] == 6
    same(r["series"], full["series"])
    assert r.series("energy_per_site").coefficients[2] == pytest.approx(-.12**2/4)


def test_ising_pair_frozen_endpoints():
    # Only the central spin fluctuates. The term at separation two comes
    # entirely from the response of this spin to both exterior endpoints.
    c = dict(model=dict(dimension=1, field=[.6, 0, 2], sites=[dict(twice_spin=1)],
                        bonds=[dict(a=0, b=0, delta=[1],
                                    J=[[0, 0, 0], [0, 0, 0], [0, 0, -.5]])]),
             expansion=dict(kind="ising", reference_axes=[[0, 0, 1]], two_particle=True,
                            order=4, momenta=[[.19]]),
             observable=dict(kind="spin", direction=[0, 0, 1]),
             dynamics=dict(probes=[dict(kind="spin", direction=[0, 1, 0])]))
    r = glc.run(c, threads=2 if glc.has_openmp else 1)
    separated = (0, 0, (2, 0, 0))
    w = r.two_particle.interaction[separated, separated, (0, 0, 0)]
    assert w[2] == pytest.approx(-.09*(1/1.5-2/2+1/2.5), abs=1e-14)
    unshared = glc.run(dict(c, limits=dict(reuse_response=False, excitation_graphs=False)))
    same(r["series"], unshared["series"])
    same(r["two_particle"]["interaction"], unshared["two_particle"]["interaction"])
    same(r["two_particle"]["probes"], unshared["two_particle"]["probes"])
    c["expansion"].update(two_particle=False, excitations=True)
    single = glc.run(c)
    for name in single.series_names:
        same(r["series"][name], single["series"][name])
    same(r["bands"], single["bands"])


def test_ising_pair_folded_anisotropic_chain():
    """Changing the cell must preserve all displacements and probe phases."""
    j = [[-.3, .05, .07], [-.03, -.24, .11], [.2, -.1, -.7]]
    c = dict(model=dict(dimension=1, field=[.3, .2, 2], sites=[dict(twice_spin=1)],
                        bonds=[dict(a=0, b=0, delta=[1], J=j)]),
             expansion=dict(kind="ising", reference_axes=[[0, 0, 1]], two_particle=True,
                            order=3, momenta=[[.173]]),
             dynamics=dict(probes=[dict(kind="bond", bond_indices=[0], tensor=j)]),
             limits=dict(max_states=2048))
    a = glc.run(c)
    assert a["two_particle"]["ising_support"]["energy"] > 0
    full = glc.run(dict(c, limits=dict(max_states=256, compact_states=False)))
    same(a["series"], full["series"])
    same(a["two_particle"]["momenta"], full["two_particle"]["momenta"])
    c["model"].update(sites=[dict(twice_spin=1, position=[x]) for x in (0, .5)],
                      bonds=[dict(a=0, b=1, delta=[0], J=j), dict(a=1, b=0, delta=[1], J=j)])
    c["expansion"].update(reference_axes=[[0, 0, 1]]*2, momenta=[[.346]])
    c["dynamics"]["probes"][0]["bond_indices"] = [0, 1]
    b = glc.run(c, threads=2 if glc.has_openmp else 1)

    def unfold(pair):
        i, j, t = pair
        return (0, 0, (2*t[0]+j-i, 0, 0))

    original = a.two_particle.interaction
    for sub in (0, 1):
        mapped = {(unfold(i), unfold(j), (2*t[0]+j[0]-i[0], 0, 0)): values
                  for (i, j, t), values in b.two_particle.interaction.items() if i[0] == sub}
        for k in original.keys() | mapped.keys():
            assert original.get(k, (0,)*4) == pytest.approx(mapped.get(k, (0,)*4), abs=1e-12)
    for key in ("energy_per_site", "one_particle_weight_q0_probe0", "two_particle_weight_q0_probe0"):
        same(a["series"][key], b["series"][key])


def test_ising_pair_boundary_cache():
    import runpy
    bench = runpy.run_path(str(ROOT / "scripts/check_ising_boundary.py"))
    c = bench["model"](2, 2, threads=2 if glc.has_openmp else 1)
    c["dynamics"] = dict(probes=[dict(kind="spin", direction=[0, 1, 0])])
    counts = []
    for budget in (0, 1, 4096, 1 << 20):
        c["limits"]["kernel_cache_bytes"] = budget
        r = bench["check"](c, exhaustive=budget == 1 << 20)
        counts.append(r["one_hits"] + r["two_hits"])
    assert counts[0] == counts[1] == 0 < counts[2] < counts[3]
    c["limits"].update(excitation_graphs=False)
    r = bench["check"](c, exhaustive=False)
    assert r["one_hits"] == r["two_hits"] == 0
    # Unequal spins, reversed directed tensors, repeated and distinct
    # links, noncollinear axes, a complex response and local doubles.
    for seed in range(3):
        report = bench["check"](bench["mixed"](seed))
        assert report["one_hits"] and report["two_hits"]


def test_ising_pair_boundary_requires_exact_closure():
    import runpy
    bench = runpy.run_path(str(ROOT / "scripts/check_ising_boundary.py"))
    assert bench["conserving_bands"]()["energies"] == 162
    c = bench["model"](2, 2, "conserving", spin=2, threads=1)
    c["model"]["bonds"][0]["J"][0][0] += 1.e-10
    fast = glc.run(c)
    t = fast["two_particle"]
    assert 0 < t["ising_support"]["closed_boundaries"] < t["cluster_count"]
    assert t["one_frozen_solves"] > 0 and t["two_frozen_solves"] > 0
    bench["check"](c)


def test_ising_pair_resonances():
    ordered = glc.load_example("tfim_square_ordered")
    ordered["expansion"].update(algorithm="clusters", order=1, two_particle=True,
                                excitations=True, momenta=[])
    ordered["symmetry"] = dict(enabled=False)
    ordered.pop("observable", None)
    with pytest.raises(RuntimeError, match="two-particle resonance.*frozen exterior grade 2"):
        glc.run(ordered)
    neel = glc.load_example("neel_square")
    neel["expansion"].update(order=3, algorithm="clusters", two_particle=True, momenta=[])
    neel["symmetry"] = dict(enabled=False)
    neel.pop("observable", None)
    mixed = glc.run(neel, order=2)
    t = mixed["two_particle"]
    s = t["ising_support"]
    assert t["known_order"] == 2 and t["compact_solves"] and t["full_solves"]
    assert s["compact_frozen_solves"] and s["full_frozen_solves"]
    control = glc.run(dict(neel, limits=dict(compact_states=False)), order=2)
    same(mixed["series"], control["series"])
    same(t["interaction"], control["two_particle"]["interaction"])
    with pytest.raises(RuntimeError, match="two-particle resonance.*frozen exterior grade 1"):
        glc.run(neel)
    neel["limits"] = dict(max_states=3)
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(neel)


def test_two_particle_rejects_invalid_input():
    config = glc.load_example("tfim_chain")
    config["expansion"]["two_particle"] = True
    for option in ({"kind": "high_temperature"}, {"kind": "ising"},
                   {"algorithm": "sites"}, {"arithmetic": "rational"},
                   {"excitations": False}):
        invalid = copy.deepcopy(config)
        invalid["expansion"].update(option)
        with pytest.raises((RuntimeError, ValueError), match="two_particle"):
            glc.run(invalid)
    invalid = glc.load_example("spin_one_multilevel")
    invalid["expansion"]["two_particle"] = True
    with pytest.raises((RuntimeError, ValueError), match="two_particle"):
        glc.run(invalid)
    spin_one = copy.deepcopy(config)
    spin_one["model"]["sites"][0]["spin"] = 1
    assert glc.run(spin_one).two_particle.double_occupancy
    spin_one["model"]["sites"][0]["onsite"] = [[.1, 0, 0], [0, 0, 0], [0, 0, .1]]
    with pytest.raises(ValueError, match="no conserved spin projection"):
        glc.run(spin_one)
    for limit in ("max_clusters", "max_states"):
        invalid = copy.deepcopy(config)
        invalid["limits"] = {limit: 1}
        with pytest.raises(RuntimeError, match=limit):
            glc.run(invalid)


def test_two_particle_rejects_corrupt_table(tmp_path):
    config = glc.load_example("tfim_chain")
    config["expansion"]["two_particle"] = True
    result = glc.run(config, order=2)
    path = tmp_path / "bad.json"
    for mutate in (
        # Delete just one member of a conjugate pair. A diagonal entry
        # is its own partner and can be absent from a sparse table.
        lambda p: p["interaction"].pop(next(
            i for i, entry in enumerate(p["interaction"]) if any(entry["displacement"]))),
        lambda p: p["interaction"].append(p["interaction"][0]),
        lambda p: p["interaction"][0]["coefficients"].pop(),
        lambda p: p["interaction"][0].update(row=-1),
        lambda p: p["interaction"][0].update(displacement=[0, .5, 0]),
        lambda p: p["pair_types"][0].update(relative=[0, 0, 0]),
        lambda p: p.update(known_order=3),
    ):
        data = result.to_dict()
        mutate(data["two_particle"])
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            glc.Result.load(path)


def test_pair_spectrum_cli_and_truncation(tmp_path):
    cfg = glc.load_example("tfim_chain")
    cfg["expansion"].update(two_particle=True, order=6, momenta=[])
    r = glc.run(cfg)
    path = tmp_path / "pairs.json"
    r.save(path)
    q = [[0], [.193], [.25], [.5]]
    options = dict(at=.5, cutoff=32, mesh=64, order=4)
    points = glc.Result.load(path).pair_spectrum(q, **options)
    command = [CLI, "pair-spectrum", path, "--at", "0.5", "--cutoff", "32",
               "--mesh", "64", "--order", "4", "--momenta", json.dumps(q)]
    cli = subprocess.run(command, capture_output=True, text=True, check=True)
    same(points, json.loads(cli.stdout))
    for p in points:
        assert p["order"] == 4 and len(p["box_energies"]) == 32
        assert not p["candidates"]
    assert points[0]["continuum"][0] == pytest.approx([2, 6])
    assert r.order == 6
    assert r.pair_spectrum([[0]], cutoff=2, order=2)[0]["order"] == 2
    for bad in (dict(cutoff=2), dict(cutoff=0), dict(cutoff=8, mesh=3),
                dict(cutoff=8, order=7), dict(cutoff=8, max_dimension=7)):
        with pytest.raises((ValueError, RuntimeError)):
            r.pair_spectrum(q, **bad)
    cfg["expansion"].update(two_particle=False)
    with pytest.raises(ValueError, match="two_particle"):
        glc.run(cfg).pair_spectrum(q, **options)
    data = r.to_dict()
    data["two_particle"]["interaction"].pop(0)
    path.write_text(json.dumps(data))
    broken = subprocess.run(command, capture_output=True, text=True)
    assert broken.returncode != 0 and "conjugate" in broken.stderr


def test_pair_spectrum_ring_projection():
    """Project a lab-frame ring onto momentum, without re-anchoring a hop."""
    np = pytest.importorskip("numpy")
    from itertools import combinations

    cfg = glc.load_example("anisotropic_chain")
    cfg["expansion"].update(two_particle=True, order=3, momenta=[])
    result = glc.run(cfg, threads=1, symmetry=False)
    # Choose a ring long enough that retained separations cannot wrap into
    # each other via any single hop of this truncated Hamiltonian.
    length, cutoff, lam = 12, 3, .24
    count = len(cfg["model"]["sites"])
    assert count == 2
    sites = count * length
    momenta = [[2/length], [-2/length], [1 + 2/length]]
    points = result.pair_spectrum(momenta, at=lam, cutoff=cutoff, mesh=24)

    def site(a, cell):
        return a + count*(cell % length)

    def value(coeffs):
        return sum(z*lam**n for n, z in enumerate(coeffs))

    h = np.zeros((sites, sites), complex)
    for e in result["hopping"]:
        v = value(complex(*z) for z in e["coefficients"])
        for x in range(length):
            h[site(e["a"], x), site(e["b"], x+e["delta"][0])] += v
    pairs = list(combinations(range(sites), 2))
    index = {pair: n for n, pair in enumerate(pairs)}
    i, j = np.array(pairs).T[:, :, None]
    k, l = np.array(pairs).T[:, None, :]
    full = (h[i, k]*(j == l) + h[i, l]*(j == k) + h[j, k]*(i == l) + h[j, l]*(i == k))

    def row(t, x):
        a, b, d = t
        return index[tuple(sorted((site(a, x), site(b, x+d[0]))))]

    for (a, b, d), coefficients in result.two_particle.interaction.items():
        for x in range(length):
            full[row(a, x), row(b, x+d[0])] += value(coefficients)
    types = [(a, b, (d, 0, 0)) for d in range(cutoff+1)
             for a in range(count) for b in range(count) if d or a < b]
    for p in points:
        basis = np.zeros((len(pairs), len(types)), complex)
        for column, t in enumerate(types):
            for x in range(length):
                basis[row(t, x), column] = np.exp(2j*np.pi*p["q"][0]*x) / math.sqrt(length)
        direct = np.linalg.eigvalsh(basis.conj().T @ full @ basis)
        assert p["box_energies"] == pytest.approx(direct, rel=1e-12, abs=1e-12)
        assert len(p["continuum"]) == 3
    assert points[0]["box_energies"] == pytest.approx(points[2]["box_energies"])



def test_pair_response_ising_series():
    cfg = glc.load_example("tfim_chain_dynamics")
    cfg["expansion"].update(order=6, two_particle=True, momenta=[[0], [.25], [.5]])
    cfg["dynamics"]["probes"].append(
        {"kind": "onsite", "name": "identity", "matrices": [[[1, 0], [0, 1]]]})
    r = glc.run(cfg)
    assert r.two_particle.probes == ("Sz", "Sy", "Sx", "identity")
    for j in (0, 1, 3):
        assert all(abs(c) < 1e-14 for row in r.two_particle.transitions[j].values() for c in row)
    # Transverse spin creates a fermion pair. Compare the formal product,
    # which differs at finite order from squaring the evaluated amplitude.
    expected = [[0, 0, .25, 0, 0, 0, 0], [0, 0, 1/8, 0, -1/64, 0, 1/128],
                [0, 0, 0, 0, 1/16, 0, 0]]
    for j, values in enumerate(expected):
        key = f"two_particle_weight_q{j}_probe2"
        assert r["series"][key]["coefficients"] == pytest.approx(values)
    for p in r.pair_spectrum([[0]], cutoff=36, at=.5):
        d = p["response"]
        assert d["sum_rule_residual"] < 1e-13
        assert d["total_tensor"][2][2][0] == pytest.approx(.06252015568315983, abs=1e-13)
        same(d["total_tensor_series"], r["two_particle"]["momenta"][0]["total_tensor_series"])
    cfg["expansion"]["two_particle"] = False
    one = glc.run(cfg)
    same(r["dynamics"]["momenta"], one["dynamics"]["momenta"])
    with pytest.raises(ValueError, match="probes"):
        glc.Result({**r.to_dict(), "two_particle": {**r["two_particle"], "probes": []}})


def test_pair_response_bond_cli(tmp_path):
    cfg = glc.load_example("tfim_chain")
    cfg["model"]["field"] = [0, 0, 2]
    cfg["model"]["bonds"][0]["J"] = [[-.5, 0, 0], [0, -.5, 0], [0, 0, -1]]
    cfg["expansion"].update(two_particle=True, order=3, momenta=[])
    cfg["dynamics"] = {"probes": [
        {"kind": "bond", "name": "Q", "bond_indices": [0], "tensor": [[1, 0, 0], [0, -1, 0], [0, 0, 0]]},
        {"kind": "bond", "name": "R", "bond_indices": [0], "tensor": [[0, 1, 0], [1, 0, 0], [0, 0, 0]]}]}
    r = glc.run(cfg)
    path = tmp_path / "pair-probes.json"
    r.save(path)
    grid, q = [4.75, 5., 6.25], [[0], [.5]]
    points = glc.Result.load(path).pair_spectrum(q, cutoff=48, frequencies=grid, eta=.1)
    cmd = [CLI, "pair-spectrum", path, "--momenta", json.dumps(q), "--cutoff", "48",
           "--frequencies", json.dumps(grid), "--eta", "0.1"]
    same(points, json.loads(subprocess.check_output(cmd, text=True)))
    formal = glc.Result.load(path).pair_bound_series(q, cutoff=48, order=3, mesh=64)
    cmd_series = [CLI, "pair-bound-series", path, "--momenta", json.dumps(q),
                  "--order", "3", "--mesh", "64", "--cutoff", "48"]
    same(formal, json.loads(subprocess.check_output(cmd_series, text=True)))
    assert formal[0]["probes"] == ["Q", "R"]
    assert formal[0]["status"] == "resolved"
    pole = formal[0]["shells"][0]["poles"][0]
    assert pole["energy"] == pytest.approx([4, .75, 0, 0])
    assert pole["tensor_order"] == 2
    assert pole["tensor"][0][0][1] == pytest.approx([0, 3/16])
    assert formal[1]["shells"][0]["poles"][0]["energy"] == pytest.approx([4, 1, 0, 0])
    for bad in (dict(order=0), dict(order=4), dict(tolerance=0), dict(mesh=5),
                dict(tolerance=float("nan")), dict(max_dimension=8)):
        with pytest.raises((ValueError, RuntimeError)):
            r.pair_bound_series(q, cutoff=48, **bad)
    assert subprocess.run(cmd_series + ["--at", "0.5"], capture_output=True).returncode != 0
    d = points[0]["response"]
    assert d["probes"] == ["Q", "R"]
    assert d["groups"][0]["tensor"][0][1] == pytest.approx([0, 3/16])
    assert points[1]["response"]["groups"][1]["multiplicity"] == 47
    for w, tensor in zip(grid, points[1]["response"]["structure_factor"]):
        exact = .25 * .1 / (math.pi * ((w - 5)**2 + .1**2))
        assert tensor[0][0] == pytest.approx([exact, 0])
        assert tensor[0][1] == pytest.approx([0, exact])
    for bad in (dict(eta=.1), dict(frequencies=[1]), dict(frequencies=[1], eta=0),
                dict(frequencies=[1], eta=-1), dict(frequencies=[float("inf")], eta=.1)):
        with pytest.raises((RuntimeError, ValueError)):
            r.pair_spectrum(q, cutoff=48, **bad)
    for change in ({"row": -1}, {"component": 2}, {"coefficients": []}):
        data = r.to_dict()
        data["two_particle"]["probes"][0]["transition_amplitudes"][0].update(change)
        with pytest.raises(ValueError):
            glc.Result(data)
        path.write_text(json.dumps(data))
        assert subprocess.run(cmd, capture_output=True).returncode != 0
    # A remote bond creates a pair even when V is identically zero.
    cfg["model"]["bonds"][0].update(delta=[2], J=[[0]*3]*3)
    free = glc.run(cfg, order=0)
    assert not free.two_particle.interaction
    assert free.two_particle.transitions[0][(0, 0, (2, 0, 0)), 1, (0, 0, 0)] == (.5,)
    with pytest.raises(ValueError, match="probe support"):
        free.pair_spectrum(q, cutoff=1)
    assert free.pair_spectrum(q, cutoff=2)[0]["response"]["total_tensor"][0][0] == [.25, 0.]
    del cfg["dynamics"]
    with pytest.raises(ValueError, match="probes"):
        glc.run(cfg).pair_spectrum(q, cutoff=2, frequencies=grid, eta=.1)


def test_pair_response_dimer_phases():
    # An isolated dimer has an even block with bare gap 5, off-diagonal -lambda/2.
    # The two site amplitudes interfere with a relative phase exp(i*pi*q).
    import cmath
    cfg = {
        "model": {"dimension": 1, "field": [0, 0, 2],
                  "sites": [{"position": [0]},
                            {"position": [.5], "g": [[1, 0, 0], [0, 1, 0], [0, 0, 1.5]]}],
                  "bonds": [{"a": 0, "b": 1, "delta": [0],
                             "J": [[-1, 0, 0], [0, 1, 0], [0, 0, 0]]}]},
        "expansion": {"kind": "high_field", "two_particle": True, "order": 6, "momenta": []},
        "dynamics": {"probes": [{"kind": "moment", "direction": [0, 0, 1]},
                                {"kind": "spin", "direction": [0, 0, 1], "weights": [1, 0]}]}}
    for p in glc.run(cfg).pair_spectrum([[.25], [-.25], [1.25]], cutoff=3, at=.2):
        a = 1 + 1.5*cmath.exp(1j*math.pi*p["q"][0])
        for n, tensor in enumerate(p["response"]["total_tensor_series"]):
            scale = (-1/25)**(n//2-1)/200 if n in (2, 4, 6) else 0
            assert complex(*tensor[0][0]) == pytest.approx(scale*abs(a)**2)
            assert complex(*tensor[0][1]) == pytest.approx(scale*a.conjugate())
            assert complex(*tensor[1][0]) == pytest.approx(scale*a)
            assert complex(*tensor[1][1]) == pytest.approx(scale)


def test_pair_bond_can_join_disconnected_dimers():
    # Two independent dimers coupled only by the probe Sx(1) Sx(2).
    # Each ground state is cos(phi/2)|up up> + sin(phi/2)|down down>,
    # tan(phi) = lambda/4. The distant pair amplitude is sin^2(phi/2)/4.
    cfg = {
        "model": {"dimension": 1, "field": [0, 0, 2],
                  "sites": [{"position": [i/4]} for i in range(4)],
                  "bonds": [{"a": i, "b": i+1, "delta": [0],
                             "J": [[0]*3]*3 if i == 1 else [[-1, 0, 0], [0, 1, 0], [0, 0, 0]]}
                            for i in range(3)]},
        "expansion": {"kind": "high_field", "order": 4, "two_particle": True, "momenta": [[0]]},
        "dynamics": {"probes": [{"kind": "bond", "bond_indices": [1],
                                 "tensor": [[1, 0, 0], [0, 0, 0], [0, 0, 0]]}]}}
    r = glc.run(cfg)
    cell = (0, 0, 0)
    far = r.two_particle.transitions[0][(0, 3, cell), 5, cell]
    assert far == pytest.approx([0, 0, 1/256, 0, -3/16384])
    assert r.series("two_particle_weight_q0_probe0").coefficients == pytest.approx([1/64, 0, 0, 0, 0])
    cfg["limits"] = {"max_states": 8}
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(cfg, order=2)


def test_kitaev_111_missing_weight():
    # Average the A-sublattice probe over momenta to isolate its onsite
    # spin sum rule. Through fourth order a 5x5 grid has no wrapped paths.
    np = pytest.importorskip("numpy")
    cfg = glc.load_example("kitaev_111")
    cfg["symmetry"]["enabled"] = False
    cfg["observable"] = {"kind": "spin", "direction": [0, 0, 1], "weights": [1, 0]}
    cfg["dynamics"] = {"probes": [cfg["observable"]]}
    q = [[i/5, j/5] for i in range(5) for j in range(5)]
    cfg["expansion"].update(two_particle=True, order=4, momenta=q, evaluate_at=.2)
    r = glc.run(cfg)
    m = r.series("observable_per_cell").coefficients

    def local(sector):
        rows = [r.series(f"{sector}_particle_weight_q{i}_probe0").coefficients
                for i in range(len(q))]
        return 2*np.mean(rows, axis=0)  # two physical spins per cell

    total = np.convolve(m, m)[:5] + local("one") + local("two")
    assert total == pytest.approx([.25, 0, 0, 0, -1/324], abs=1e-14)

    # A single-site probe can first excite three spins through two
    # exchanges. Independently sum the nine two-edge paths at the probe.
    sx = np.array([[0, 1], [1, 0]])/2
    sy = np.array([[0, -1j], [1j, 0]])/2
    sz = np.diag([.5, -.5])
    _, basis = np.linalg.eigh(-(sx + sy + sz)/np.sqrt(3))
    spin = [basis.conj().T @ s @ basis for s in (sx, sy, sz)]
    identity = np.eye(2)

    def op(a, b, c):
        return np.kron(np.kron(a, b), c)

    probe = op(spin[2], identity, identity)
    energies = np.array([bin(i).count("1") for i in range(8)])

    def state(v, i):
        # Nondegenerate wavefunctions for the lowest and highest levels.
        delta = energies[i] - energies
        inv = np.divide(1., delta, where=delta != 0, out=np.zeros(8))
        first = inv*v[:, i]
        return [np.eye(8)[i], first, inv*(v @ first - v[i, i]*first)]

    def intensity(v):
        ground, triple = state(v, 0), state(v, 7)
        return abs(sum(triple[2-i].conj() @ probe @ ground[i] for i in range(3)))**2

    center = sum(intensity(op(a, a, identity) + op(b, identity, b))
                 for i, a in enumerate(spin) for j, b in enumerate(spin) if i < j)
    end = sum(intensity(op(a, a, identity) + op(identity, b, b))
              for i, a in enumerate(spin) for j, b in enumerate(spin) if i != j)
    assert center + end == pytest.approx(-total[4], abs=1e-14)


@pytest.mark.parametrize("name,order,pairs", [
    ("tfim_chain_dynamics", 4, True),
    ("tfim_chain_bond_dynamics", 4, True),
    ("tfim_chain_bond_dynamics", 4, False),
    ("spin_one_multilevel", 3, False),
    ("anisotropic_chain", 3, True),
    ("kitaev_111_bond_dynamics", 3, True),
])
@pytest.mark.parametrize("arithmetic", [None, "quad"] if glc.has_quad else [None])
def test_translated_probe_reuse(name, order, pairs, arithmetic):
    cfg = glc.load_example(name, arithmetic=arithmetic)
    if name == "anisotropic_chain":
        cfg["dynamics"] = {"probes": [
            cfg["observable"],
            dict(kind="bond", bond_indices=[0, 1], tensor=[[1, 0, .5], [0, 0, 1], [.1, 0, 0]])]}
    cfg["expansion"].update(order=order, two_particle=pairs, momenta=[[.137], [-.29]])
    cfg["symmetry"] = {"enabled": False}
    a = glc.run(cfg)
    cfg.setdefault("limits", {})["reuse_response"] = False
    b = glc.run(cfg)
    fast, slow = a["dynamics"], b["dynamics"]
    assert fast["reuse_response"] and not slow["reuse_response"]
    assert fast["response_solves"] < fast["response_clusters"] == slow["response_clusters"]
    assert slow["response_clusters"] == slow["response_solves"]
    assert slow["shared_with_pair_hamiltonian"] == 0
    if pairs:
        # A joint batch can be restored from an equivalent graph instead of solved.
        shared = fast["shared_with_pair_hamiltonian"]
        hits = fast.get("shared_pair_cache_hits", 0)
        assert 0 < shared <= fast["response_solves"]
        assert shared + hits == a["two_particle"]["cluster_count"]
        assert hits <= a.get("topological_graphs", {}).get("pair", {}).get("reused", 0)
        assert not slow.get("shared_pair_cache_hits", 0)
        # Result maps use physical pair labels, independent of sparse row numbering.
        x, y = a.two_particle, b.two_particle
        for u, v in zip((x.interaction, *x.transitions), (y.interaction, *y.transitions), strict=True):
            for k in u.keys() | v.keys():
                zero = (0j,)*(order+1)
                assert u.get(k, zero) == pytest.approx(v.get(k, zero), abs=2e-13)
        same(a["two_particle"]["momenta"], b["two_particle"]["momenta"])
    else:
        assert fast["shared_with_pair_hamiltonian"] == 0
    same(a["series"], b["series"])
    same(a["hopping"], b["hopping"])
    same(fast["probes"], slow["probes"])
    same(fast["momenta"], slow["momenta"])


def test_reuse_counts_roots_and_unprobed_clusters():
    cfg = glc.load_example("anisotropic_chain")
    cfg["expansion"].update(two_particle=True, order=3)
    # Add a separate chain with no probe, independent of the original cell.
    cfg["model"]["sites"].append({"position": [.7, 0, 0]})
    cfg["model"]["bonds"].append(dict(a=2, b=2, delta=[1], J=[[.1, 0, 0], [0, .2, 0], [0, 0, .3]]))
    cfg["dynamics"] = {"probes": [dict(kind="spin", direction=[1, 0, 0], weights=[1, 1, 0])]}
    r = glc.run(cfg)
    d = r["dynamics"]
    assert d["shared_with_pair_hamiltonian"] == r["two_particle"]["cluster_count"] - 3
    assert d["response_solves"] == d["shared_with_pair_hamiltonian"] + 2
    cfg.setdefault("limits", {})["reuse_response"] = False
    ref = glc.run(cfg)
    same(r["hopping"], ref["hopping"])
    same(r["two_particle"]["interaction"], ref["two_particle"]["interaction"])
    same(d["probes"], ref["dynamics"]["probes"])
    cfg["limits"].update(reuse_response=True, max_clusters=d["response_clusters"]-1)
    with pytest.raises(RuntimeError, match="rooted response count"):
        glc.run(cfg)


def test_exponential_vs_projective_gauge():
    pytest.importorskip("numpy")
    import runpy
    check = runpy.run_path(str(ROOT/"scripts/check_pair_gauge.py"))["check"]
    assert check()["rotated_amplitude_error"] < 1e-11


def test_pair_bound_series_anisotropic():
    cfg = glc.load_example("tfim_chain")
    cfg["model"]["field"] = [0, 0, 2]
    cfg["model"]["bonds"][0]["J"] = [[-.55, .08, .15], [-.07, -.15, .11], [.13, -.12, -1.]]
    cfg["expansion"].update(two_particle=True, order=6, momenta=[])
    cfg["dynamics"] = {"probes": [{"kind": "bond", "name": "Q", "bond_indices": [0],
                                  "tensor": [[1, 0, 0], [0, -1, 0], [0, 0, 0]]}]}
    result = glc.run(cfg)
    q = [[.173]]
    p = result.pair_bound_series(q, cutoff=48, mesh=64)[0]
    pole, = p["shells"][0]["poles"]
    assert pole["status"] == "bound"
    assert p["order"] == 6 and pole["tensor_order"] == 5
    # Independent diagonalization of the same truncated Hamiltonian in a
    # larger domain. Halving lambda should reduce errors by 2^7 and 2^6.
    errors = []
    for x in (.4, .2):
        direct = result.pair_spectrum(q, cutoff=64, mesh=64, at=x)[0]
        assert direct["candidates"][0]["status"] == "bound"
        energy = sum(z*x**n for n, z in enumerate(pole["energy"]))
        weight = sum(z[0][0][0]*x**n for n, z in enumerate(pole["tensor"]))
        errors.append((abs(energy-direct["box_energies"][0]),
                       abs(weight-direct["response"]["groups"][0]["tensor"][0][0][0])))
    assert errors[0][0]/errors[1][0] == pytest.approx(128, rel=.1)
    assert errors[0][1]/errors[1][1] == pytest.approx(64, rel=.1)

    # Fold the same physics into two sublattices. A reciprocal translation
    # interchanges the bright and dark poles, leaving both energies fixed.
    cfg["model"]["sites"] = [{"twice_spin": 1, "position": [x]} for x in (0, .5)]
    j = cfg["model"]["bonds"][0]["J"]
    cfg["model"]["bonds"] = [{"a": 0, "b": 1, "delta": [0], "J": j},
                             {"a": 1, "b": 0, "delta": [1], "J": j}]
    cfg["dynamics"]["probes"][0]["bond_indices"] = [0, 1]
    folded = glc.run(cfg, order=4)
    original = result.pair_bound_series([[.173], [.673]], order=4, cutoff=48, mesh=64)
    points = folded.pair_bound_series([[.346], [1.346]], cutoff=24, mesh=64)
    for index, point in enumerate(points):
        poles = point["shells"][0]["poles"]
        assert len(poles) == 2
        for band, candidate in enumerate(poles):
            ref = original[band]["shells"][0]["poles"][0]
            same(candidate["energy"], ref["energy"])
            if index == band:
                same(candidate["tensor"], ref["tensor"])
            else:
                assert all(abs(t[0][0][0]) < 1e-14 for t in candidate["tensor"])


def higher_spin_chain(twice, order=4):
    s = twice/2
    local = [[0.]*(twice+1) for _ in range(twice+1)]
    local[2][0] = local[0][2] = math.sqrt(s*(2*s-1))
    return {
        "model": {"dimension": 1, "field": [0, 0, 2], "sites": [{"twice_spin": twice}],
                  "bonds": [{"a": 0, "b": 0, "delta": [1],
                             "J": [[-.1, 0, 0], [0, -.1, 0], [0, 0, -1]]}]},
        "expansion": {"kind": "high_field", "two_particle": True, "order": order, "momenta": []},
        "dynamics": {"probes": [
            {"kind": "onsite", "name": "Q", "matrices": [local]},
            {"kind": "bond", "name": "B", "bond_indices": [0],
             "tensor": [[1, 0, 0], [0, -1, 0], [0, 0, 0]]}]},
        "limits": {"max_states": 20000},
    }


@pytest.mark.parametrize("twice", [2, 3, 4, 8])
def test_higher_spin_relative_hamiltonian(twice, tmp_path):
    """Direct matrix elements from the physical spin ladders at fixed momentum."""
    np = pytest.importorskip("numpy")
    r = glc.run(higher_spin_chain(twice))
    s = twice/2
    local = math.sqrt(s*(2*s-1))
    cell = (0, 0, 0)
    double = (0, 0, cell)
    neighbor = (0, 0, (1, 0, 0))
    w = r.two_particle.interaction
    assert w[double, neighbor, cell][1] == pytest.approx(-.1*(local-math.sqrt(2)*s))
    assert w[neighbor, neighbor, cell][1] == pytest.approx(-1)
    assert all(abs(z) < 1e-13 for row in w.values() for z in row[2:])
    path = tmp_path/"higher.json"
    r.save(path)
    restored = glc.Result.load(path)
    assert restored.two_particle.interaction == w
    cutoff, x, q = 48, .3, .18
    p = restored.pair_spectrum([[q]], cutoff=cutoff, at=x)[0]
    same([p], json.loads(subprocess.check_output(
        [CLI, "pair-spectrum", path, "--momenta", json.dumps([[q]]),
         "--cutoff", str(cutoff), "--at", str(x)], text=True)))
    diagonal = np.full(cutoff+1, 4*s)
    diagonal[1] -= 1
    hops = np.full(cutoff, -.2*s*math.cos(math.pi*q))
    hops[0] *= local/s
    eig, vectors = np.linalg.eigh(np.diag(diagonal)+np.diag(hops, 1)+np.diag(hops, -1))
    np.testing.assert_allclose(p["box_energies"], 4+x*eig, atol=1e-12, rtol=0)
    f = vectors[:2, 0]*[local, s]
    expected = np.outer(f, f)
    np.testing.assert_allclose(np.asarray(p["response"]["groups"][0]["tensor"]) @ [1, 1j],
                               expected, atol=1e-12, rtol=0)
    pole, = restored.pair_bound_series([[q]], cutoff=cutoff)[0]["shells"][0]["poles"]
    assert pole["energy"] == pytest.approx([4, eig[0], 0, 0, 0])
    np.testing.assert_allclose(np.asarray(pole["tensor"][0]) @ [1, 1j], expected, atol=1e-12)
    assert p["response"]["sum_rule_residual"] < 1e-12
    data = r.to_dict()
    data["two_particle"]["statistics"] = "unordered_hard_core"
    with pytest.raises(ValueError):
        glc.Result(data)


def test_higher_spin_local_probe_and_large_index():
    cfg = higher_spin_chain(4, 0)
    cfg["model"]["bonds"] = []
    cfg["dynamics"]["probes"].pop()
    cfg["expansion"]["momenta"] = [[0]]
    r = glc.run(cfg)
    assert r.series("two_particle_weight_q0_probe0").coefficients[0] == pytest.approx(6)
    assert r.pair_spectrum([[0]], cutoff=3)[0]["response"]["total_tensor"][0][0][0] == pytest.approx(6)
    # 15^8 exceeds a signed product index. Magnetization conservation
    # leaves only 1+8+36 states on the largest Hamiltonian cluster.
    cfg = higher_spin_chain(14, 7)
    del cfg["dynamics"]
    cfg["limits"] = {"max_states": 45}
    r = glc.run(cfg)
    assert r["largest_cluster_states"] == 45
    assert r["two_particle"]["largest_pair_block"] == 36
    assert r["two_particle"]["compact_solves"] == 7
    cfg["limits"]["max_states"] = 44
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(cfg)
    cfg["limits"].update(compact_states=False, max_states=45)
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(cfg)


@pytest.mark.parametrize("order", [3, 4])
def test_higher_spin_probe_support(order):
    """Check joint and independent solves, complex residues and finite-frequency response."""
    cfg = higher_spin_chain(3, order)
    cfg["model"]["bonds"][0]["J"] = [[-.55, .08, .15], [-.07, -.15, .11], [.13, -.12, -1.]]
    cfg["expansion"].update(momenta=[[.173]], evaluate_at=.12)
    probes = cfg["dynamics"]["probes"]
    probes.append(dict(kind="spin", direction=[0, 1, 0], name="Sy"))
    cfg["observable"] = probes[1]
    r = glc.run(cfg, threads=2 if glc.has_openmp else 1)
    t = r["two_particle"]
    stats = t["probe_support"]
    assert 0 < stats["factorized_solves"] < stats["solves"]
    assert stats["largest_source_entries"] < stats["largest_unpacked_source_entries"]
    assert t["compact_solves"] == t["kernel_batching"]["evaluated_kernels"]
    kwargs = dict(cutoff=10, mesh=32, at=.12, frequencies=[3.5, 4., 4.6, 5.2], eta=.09)
    response = r.pair_spectrum([[.173]], **kwargs)[0]["response"]
    assert response["sum_rule_residual"] < 1e-12
    assert any(abs(row[1]) > 1e-9 for tensor in response["structure_factor"]
               for col in tensor for row in col)
    for options in [dict(pair_probe_pruning=False),
                    dict(compact_states=False, reuse_response=False, excitation_graphs=False)]:
        control = glc.run(dict(cfg, limits=dict(cfg["limits"], **options)))
        assert "probe_support" not in control["two_particle"]
        assert t["largest_cluster_states"] < control["two_particle"]["largest_cluster_states"]
        same(r["series"], control["series"])
        same(r["dynamics"]["momenta"], control["dynamics"]["momenta"])
        same(t["momenta"], control["two_particle"]["momenta"])
        other = control.pair_spectrum([[.173]], **kwargs)[0]["response"]
        for key in ("total_tensor", "structure_factor"):
            same(response[key], other[key])
        for a, b in zip(r.two_particle.transitions, control.two_particle.transitions, strict=True):
            zeros = (0,)*(order+1)
            for key in a.keys() | b.keys():
                assert a.get(key, zeros) == pytest.approx(b.get(key, zeros), abs=2e-12, rel=2e-12)


def test_higher_spin_probe_batch_limit():
    cfg = higher_spin_chain(4)
    cfg["model"]["bonds"][0]["J"] = [[-.55, .08, .15], [-.07, -.15, .11], [.13, -.12, -1.]]
    cfg["dynamics"]["probes"].append(dict(kind="spin", direction=[1, 0, 0], name="Sx"))
    cfg["expansion"].update(momenta=[[.13]], evaluate_at=.08)
    ref = glc.run(cfg)
    assert ref["two_particle"]["probe_support"]["largest_candidate_states"] > 330
    cfg["limits"]["max_states"] = 330
    reduced = glc.run(cfg)
    stats = reduced["two_particle"]["probe_support"]
    assert stats["batch_splits"] > 0 and stats["largest_candidate_states"] <= 330
    same(ref["series"], reduced["series"])
    same(ref["two_particle"]["momenta"], reduced["two_particle"]["momenta"])
    same(ref["dynamics"]["momenta"], reduced["dynamics"]["momenta"])
    # The ordinary Hamiltonian alone exceeds this budget.
    cfg["limits"]["max_states"] = 307
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(cfg)


def test_higher_spin_anisotropic_compact_equivalence():
    cfg = glc.load_example("anisotropic_chain")
    cfg["expansion"].update(order=4, two_particle=True, momenta=[])
    cfg["model"]["sites"][0]["spin"] = 1
    cfg["model"]["sites"][1]["spin"] = Fraction(3, 2)
    cfg["limits"] = {"max_states": 2000}
    cfg["observable"] = {"kind": "bond", "name": "B", "bond_indices": [1],
                         "tensor": [[1, 0, .4], [0, -1, .1], [.3, .1, 0]]}
    cfg["dynamics"] = {"probes": [cfg["observable"], {"kind": "spin", "direction": [.2, .1, .3]}]}
    fast = glc.run(cfg)
    cfg["limits"].update(compact_states=False, reuse_response=False)
    full = glc.run(cfg)
    assert fast["largest_cluster_states"] < full["largest_cluster_states"]
    assert fast["largest_wavefunction_entries"] < full["largest_wavefunction_entries"]
    assert fast["two_particle"]["full_solves"] == 0
    assert full["two_particle"]["compact_solves"] == 0
    same(fast["series"], full["series"])
    same(fast["hopping"], full["hopping"])
    for a, b in [(fast.two_particle.interaction, full.two_particle.interaction),
                 *zip(fast.two_particle.transitions, full.two_particle.transitions)]:
        for key in a.keys() | b.keys():
            assert a.get(key, (0,)*5) == pytest.approx(b.get(key, (0,)*5), abs=1e-12, rel=1e-12)
    # The ordinary static and one-particle drivers are independent checks
    # on the combined vacuum and rooted observable pass.
    cfg["expansion"]["two_particle"] = False
    del cfg["dynamics"]
    cfg["limits"]["max_states"] = 100000
    same(fast["series"], glc.run(cfg)["series"])
    del cfg["observable"]
    same(fast["hopping"], glc.run(cfg)["hopping"])


def test_higher_spin_exact_pair_cell():
    """Diagonalize the physical 3 x 4 local Hilbert space in the lab frame."""
    np = pytest.importorskip("numpy")
    cfg = glc.load_example("anisotropic_chain")
    cfg["model"]["sites"] = [{"twice_spin": 2}, {"twice_spin": 3}]
    cfg["model"]["field"] = [0, 0, 2]
    exchange = [[-.55, .08, .15], [-.07, -.15, .11], [.13, -.12, -1]]
    cfg["model"]["bonds"] = [{"a": 0, "b": 1, "delta": [0], "J": exchange}]
    cfg["expansion"].update(two_particle=True, order=7, momenta=[])
    cfg["observable"] = {"kind": "bond", "name": "B", "bond_indices": [0],
                         "tensor": [[1, 0, .4], [0, -1, .1], [.3, .1, 0]]}
    direction = [.2, .1, .3]
    cfg["dynamics"] = {"probes": [cfg["observable"], {"kind": "spin", "direction": direction}]}

    def spin(s):
        m = np.arange(s, -s-1, -1)
        a = np.diag(np.sqrt(s*(s+1)-m[1:]*(m[1:]+1)), 1)
        return [(a+a.T)/2, (a-a.T)/2j, np.diag(m)]

    left = [np.kron(z, np.eye(4)) for z in spin(1)]
    right = [np.kron(np.eye(3), z) for z in spin(1.5)]

    def bond(j):
        return sum(j[i][k]*left[i]@right[k] for i in range(3) for k in range(3))

    x = .04
    e, v = np.linalg.eigh(-2*(left[2]+right[2])+x*bond(exchange))
    probes = [bond(cfg["observable"]["tensor"]), sum(a*(b+c) for a, b, c in zip(direction, left, right))]
    f = np.column_stack([o@v[:, 0] for o in probes])
    result = glc.run(cfg)
    p = result.pair_spectrum([[0]], cutoff=2, at=x)[0]
    for k in range(3, 6):
        a = v[:, k].conj()@f
        expected = np.outer(a.conj(), a)/2
        g = min(p["response"]["groups"], key=lambda g: abs(g["energy"]-e[k]+e[0]))
        assert g["multiplicity"] == 1
        assert abs(g["energy"]-(e[k]-e[0])) < 1e-11
        np.testing.assert_allclose(np.asarray(g["tensor"]) @ [1, 1j], expected, atol=1e-11, rtol=0)


def pair_worker_input(mode):
    if mode == "square":
        cfg = higher_spin_chain(2, 3)
        cfg["model"]["dimension"] = 2
        bond = cfg["model"]["bonds"][0]
        bond.update(delta=[1, 0], J=[[-.55, .08, .15], [-.07, -.15, .11], [.13, -.12, -1.]])
        cfg["model"]["bonds"].append(dict(bond, delta=[0, 1]))
        cfg["dynamics"]["probes"].pop()
        cfg["observable"] = dict(kind="spin", direction=[1, 0, 0])
        cfg["expansion"]["momenta"] = [[.21, .32]]
        return cfg
    cfg = glc.load_example("kitaev_111_bond_dynamics" if mode == "bond" else "kitaev_111")
    cfg["expansion"].update(two_particle=True, order=3, evaluate_at=.2,
                            momenta=[[0, 0], [.5, 0], [1/3, -1/3]])
    cfg["symmetry"] = dict(enabled=mode == "symmetry")
    if mode in ("spin", "symmetry"):
        cfg["dynamics"] = dict(probes=[dict(kind="spin", direction=[0, 0, 1]),
                                       dict(kind="spin", direction=[0, 0, 1], weights=[1, 0])])
    return cfg


def check_pair_tables(serial, parallel):
    for key in ("series", "hopping", "bands"):
        assert serial.get(key) == parallel.get(key)
    for key, counters in (("two_particle", {"workers", "hamiltonian_workers",
                                           "response_workers", "kernel_batching"}),
                          ("dynamics", {"worker_threads"})):
        left, right = serial.get(key, {}), parallel.get(key, {})
        assert left.keys() == right.keys()
        for field in left.keys() - counters:
            assert left[field] == right[field], field


@pytest.mark.skipif(not glc.has_openmp, reason="requires worker pool")
@pytest.mark.parametrize("mode,share,batch", [
    ("hamiltonian", True, 0), ("spin", True, 7), ("spin", False, 2),
    ("bond", True, 8), ("bond", False, 7), ("symmetry", True, 0),
    ("square", True, 0), ("square", False, 7), ("square", True, 1)])
def test_pair_workers(mode, share, batch):
    if mode == "symmetry" and not glc.has_spglib:
        pytest.skip("requires spglib")
    cfg = pair_worker_input(mode)
    cfg["limits"].update(reuse_response=share, worker_batch_size=batch)
    serial = glc.run(cfg, threads=1)
    parallel = glc.run(cfg, threads=4)
    check_pair_tables(serial, parallel)
    assert serial["two_particle"]["workers"] == 1
    p = parallel["two_particle"]
    b = p["kernel_batching"]
    assert b["cluster_limit"] == (batch or 8)
    assert b["largest_kernel_batch"] <= b["cluster_limit"]
    assert b["evaluated_kernels"] == p["compact_solves"] + p["full_solves"]
    assert p["workers"] <= min(4, b["largest_kernel_batch"])
    assert p["workers"] == 1 if batch == 1 else p["workers"] > 1
    assert parallel["worker_threads"] >= p["workers"] >= p["hamiltonian_workers"] >= 1
    if mode == "hamiltonian":
        assert p["response_workers"] == 0
    else:
        assert p["response_workers"] == parallel["dynamics"]["worker_threads"] >= 1
        if batch > 1:
            assert p["response_workers"] > 1


def test_pair_batch_budget():
    threads = 4 if glc.has_openmp else 1
    cfg = pair_worker_input("square")
    ref = glc.run(cfg, threads=1)
    one = ref["two_particle"]["kernel_batching"]["largest_job_workspace_estimate"]
    cfg["limits"]["max_pair_workspace_bytes"] = one
    bounded = glc.run(cfg, threads=threads)
    check_pair_tables(ref, bounded)
    b = bounded["two_particle"]["kernel_batching"]
    assert b["peak_batch_workspace_estimate"] == b["workspace_target_bytes"] == one
    for invalid in (one-1, 0, -1, .5, True):
        cfg["limits"]["max_pair_workspace_bytes"] = invalid
        with pytest.raises(ValueError, match="max_pair_workspace_bytes"):
            glc.run(cfg, threads=threads)
    del cfg["limits"]["max_pair_workspace_bytes"]
    cfg["limits"]["worker_batch_size"] = 65537
    with pytest.raises(ValueError, match="worker_batch_size"):
        glc.run(cfg, threads=threads)


def test_pair_worker_errors_and_narrow_levels():
    cfg = higher_spin_chain(3, 3)
    del cfg["dynamics"]
    if not glc.has_openmp:
        with pytest.raises(ValueError, match="OpenMP"):
            glc.run(cfg, threads=2)
        return
    chain = glc.run(cfg, threads=4)
    assert chain["two_particle"]["workers"] == 1
    assert chain["two_particle"]["kernel_batching"]["largest_kernel_batch"] == 1
    # Multiple jobs fail at the same size. The first failing cluster must
    # follow traversal order, independent of which worker finishes first.
    for reuse in (True, False):
        cfg = pair_worker_input("square")
        cfg["limits"].update(max_states=20, reuse_response=reuse)
        with pytest.raises(RuntimeError, match="max_states.*cluster") as serial:
            glc.run(cfg, threads=1)
        for n in (2, 4):
            with pytest.raises(RuntimeError) as parallel:
                glc.run(cfg, threads=n)
            assert str(parallel.value) == str(serial.value)


def test_higher_spin_resonance_and_mixed_exclusion():
    cfg = higher_spin_chain(2, 1)
    del cfg["dynamics"]
    cfg["model"]["sites"].append({"twice_spin": 1, "g": [[1, 0, 0], [0, 1, 0], [0, 0, 2]]})
    bond = cfg["model"]["bonds"][0]
    bond.update(b=1, delta=[0], J=[[-.55, .08, .15], [-.07, -.15, .11], [.13, -.12, -1]])
    with pytest.raises(RuntimeError, match="two-particle resonance"):
        glc.run(cfg)
    bond["J"] = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
    r = glc.run(cfg)
    assert r["two_particle"]["full_solves"] == 1
    assert r["two_particle"]["compact_solves"] == 0
    assert len(r.pair_spectrum([[0]], cutoff=1)[0]["box_energies"]) == 6
    data = r.to_dict()
    data["two_particle"]["pair_types"].append({"a": 1, "b": 1, "relative": [0, 0, 0]})
    with pytest.raises(ValueError, match="forbidden double"):
        glc.Result(data)
