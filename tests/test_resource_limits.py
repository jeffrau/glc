"""Synthetic resource-limit cases, independent of production inputs."""
import ctypes
import json
import os
from pathlib import Path
import runpy
import subprocess

import pytest
import glc

ROOT = Path(__file__).resolve().parents[1]
CLI = Path(os.environ.get("GLC_TEST_BINARY", ROOT / "build/python-interface/glc"))


def spin_pair(kind="high_temperature", twice_spin=16, **limits):
    # 17 x 17 exceeds the old default. Keep a single bond in an isolated cell.
    bond = dict(a=0, b=1, delta=[0], J=[[1,0,0], [0,0,0], [0,0,2]])
    model = dict(sites=[dict(twice_spin=twice_spin) for _ in range(2)], bonds=[bond])
    if kind == "high_field":
        model["field"] = [0, 0, 10]
    return dict(model=model, expansion=dict(kind=kind, order=2, excitations=kind == "high_field"),
                limits=dict(selection_rules=False, thermal_path_weights=False, **limits))


@pytest.mark.parametrize("kind", ["high_field", "high_temperature"])
def test_spin_state_limit(kind, tmp_path):
    cfg = spin_pair(kind)
    result = glc.run(cfg)
    assert "max_states" not in result["input"]["limits"]
    assert glc.run(spin_pair(kind, max_states=1 << 22))["series"] == result["series"]
    if kind == "high_field":
        assert result["largest_cluster_states"] == 289
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(spin_pair(kind, max_states=256))
    path = tmp_path / "input.json"
    path.write_text(json.dumps(cfg))
    assert json.loads(subprocess.check_output([CLI, "run", path]))["series"] == result["series"]


@pytest.mark.parametrize("storage", ["auto", "dense", "sparse"])
def test_compact_limit(storage):
    m = glc.Model()
    n = 9
    a = m.add_local([[i if i == j else 0 for i in range(n)] for j in range(n)],
                    {"D": [[1]*n for _ in range(n)]})
    m.add_product(a, "D", a, "D", [1], 0.125)
    cfg = m.request(order=2, excitations=True, wave_storage=storage)
    result = glc.run(cfg)
    assert result["largest_cluster_states"] > 256
    cfg["limits"]["max_states"] = 1 << 22
    assert glc.run(cfg).hopping == result.hopping
    cfg["limits"]["max_states"] = 256
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(cfg)


@pytest.mark.skipif(not glc.has_exact, reason="rational solver disabled")
def test_exact_state_limit():
    cfg = spin_pair(twice_spin=1)
    cfg["expansion"] = dict(kind="high_temperature", order=2, arithmetic="rational")
    del cfg["limits"]
    result = glc.run(cfg)
    assert "max_states" not in result["input"]["limits"]
    cfg["limits"] = dict(max_states=1 << 22)
    assert glc.run(cfg)["input"]["limits"]["max_states"] == 1 << 22
    cfg["limits"]["max_states"] = 3
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(cfg)


@pytest.mark.parametrize("invalid", [0, -1, True, 3.5, 1 << 32])
def test_state_limit_validation(invalid):
    with pytest.raises(ValueError, match="max_states"):
        glc.run(spin_pair(twice_spin=1, max_states=invalid))


def test_dense_guards_follow_actual_backend_and_sector():
    # Diagonal operators on 289 states have tiny invariant sectors.
    cfg = spin_pair(max_local_workspace_bytes=2048)
    cfg["model"]["bonds"][0]["J"][0][0] = 0
    reference = glc.run(cfg)
    cfg["limits"]["sector_blocks"] = False
    with pytest.raises(ValueError, match="full thermal assembly.*max_local_workspace_bytes"):
        glc.run(cfg)
    cfg["limits"]["max_local_workspace_bytes"] = 32 << 20
    assert glc.run(cfg)["series"] == reference["series"]
    with pytest.raises(ValueError, match="thermal sector.*max_local_workspace_bytes"):
        glc.run(spin_pair(twice_spin=2, max_local_workspace_bytes=1))

    # The sparse Bloch solver needs no full-size unitary matrices.
    cfg = spin_pair("high_field", twice_spin=1, max_local_workspace_bytes=1)
    reference = glc.run(cfg)
    cfg["limits"]["parity_bloch"] = False
    with pytest.raises(ValueError, match="unitary hopping.*max_local_workspace_bytes"):
        glc.run(cfg)
    cfg["limits"]["max_local_workspace_bytes"] = 1 << 20
    assert glc.run(cfg).hopping == reference.hopping


def test_dense_response_worker_budget():
    cfg = dict(model=dict(sites=[{}], field=[0,0,1]),
               expansion=dict(kind="high_temperature", order=2),
               observables=[dict(kind="spin", name="X", direction=[1,0,0])],
               limits=dict(max_local_workspace_bytes=1))
    with pytest.raises(ValueError, match="thermal derivative.*max_local_workspace_bytes"):
        glc.run(cfg)
    cfg["limits"]["max_local_workspace_bytes"] = 8 * 4 * 2 * ctypes.sizeof(ctypes.c_longdouble)
    glc.run(cfg, threads=1)
    if glc.has_openmp:
        with pytest.raises(ValueError, match="thermal derivative.*max_local_workspace_bytes"):
            glc.run(cfg, threads=2)


def test_dense_isolated_projection_guard():
    cfg = dict(model=dict(sites=[dict(twice_spin=2, onsite=[[3,0,0], [0,2,0], [0,0,0]])],
                          bonds=[dict(a=0, b=0, delta=[1], J=[[.1,0,0], [0,.1,0], [0,0,.1]])]),
               expansion=dict(kind="high_field", order=2, isolated_pair=dict(bare_energy=3),
                              momenta=[[0]]))
    assert glc.run(cfg)["isolated_pair"]["momenta"]
    cfg["limits"] = dict(max_local_workspace_bytes=1)
    with pytest.raises(ValueError, match="isolated pair projection.*max_local_workspace_bytes"):
        glc.run(cfg)


def test_sparse_pair_uses_independent_budgets():
    model = glc.Model()
    a = model.add_local([[0,0,0], [0,2,0], [0,0,7]], {"O": [[0,1,0], [1,1,1], [0,1,0]]})
    model.add_product(a, "O", a, "O", [1], 0.125)

    def solve(**limits):
        return glc.run(model.request(order=2, excitations=True, two_particle=True,
                                     wave_storage="sparse", limits=limits))

    implicit, explicit = solve(), solve(max_states=12_000_000)
    assert "max_states" not in implicit["input"]["limits"]
    assert implicit["series"] == explicit["series"]
    assert implicit["two_particle"] == explicit["two_particle"]
    assert implicit.hopping == explicit.hopping
    for key in ("max_states", "max_support_workspace_bytes", "max_local_workspace_bytes"):
        with pytest.raises((RuntimeError, ValueError), match=key):
            solve(**{key: 1})


@pytest.mark.parametrize("kind", ["high_temperature", "high_field"])
def test_spin_support_budget(kind):
    for budget in (1, 0, -1, True, 0.5):
        with pytest.raises(ValueError, match="max_support_workspace_bytes"):
            glc.run(spin_pair(kind, twice_spin=2, max_support_workspace_bytes=budget))
    # Enough for the state indices, too little for the bond triplets.
    with pytest.raises(ValueError, match="max_support_workspace_bytes"):
        glc.run(spin_pair(kind, twice_spin=2, max_support_workspace_bytes=1024))


def test_exact_workspace_and_order_preserved():
    if not glc.has_exact:
        pytest.skip("rational solver disabled")
    cfg = spin_pair(twice_spin=1)
    cfg["expansion"] = dict(kind="high_temperature", order=2, arithmetic="rational")
    cfg["limits"] = dict(exact_workspace_bytes=1)
    with pytest.raises(RuntimeError, match="exact_workspace_bytes"):
        glc.run(cfg)
    cfg["limits"] = dict(max_states=0)
    with pytest.raises(ValueError, match="max_states"):
        glc.run(cfg)


def test_examples_inherit_limits(monkeypatch):
    for name in ("heisenberg_square_spin_one", "kitaev_111_bond_dynamics", "neel_square_sites"):
        cfg = glc.load_example(name)
        assert "max_states" not in cfg["limits"]
    examples = ROOT / "examples/python"
    cfg = runpy.run_path(str(examples / "thermal_response.py"))["request"]()
    assert "max_states" not in cfg.get("limits", {})

    # Inspect the fixed example request before any physics calculation.
    class Captured(Exception):
        pass

    def capture(cfg, **options):
        raise Captured(cfg.get("limits", {}).get("max_states"))

    monkeypatch.setattr(glc, "run", capture)
    with pytest.raises(Captured) as exc:
        runpy.run_path(str(examples / "two_particle.py"), run_name="__main__")
    assert exc.value.args == (None,)


def test_local_vacuum_budget_and_middle_edge():
    # Every excited level is one step away. At order two only the
    # vacuum row and column contribute. At order three the interior
    # matrix contributes as well.
    d = 32
    m = glc.model()
    h0 = [[i if i == j else 0 for j in range(d)] for i in range(d)]
    m.add_local(h0, {}, v=[[1] * d for _ in range(d)])

    def run(n, **limits):
        return glc.local_product(m, order=n, limits=limits).run().energy_per_cell.coefficients

    small = dict(max_support_workspace_bytes=9000)
    ref = run(3, compact_states=False)
    assert ref[2] == pytest.approx(-sum(1/i for i in range(1, d)))
    assert run(2, **small) == pytest.approx(ref[:3])
    assert run(3) == pytest.approx(ref)
    with pytest.raises(ValueError, match="max_support_workspace_bytes"):
        run(2, selection_rules=False, **small)
    with pytest.raises(ValueError, match="max_support_workspace_bytes"):
        run(3, matrix_free_vacuum=False, **small)
    assert run(3, **small) == pytest.approx(ref)
    with pytest.raises(ValueError, match="matrix_free_vacuum"):
        run(3, matrix_free_vacuum=1)
    with pytest.raises(ValueError, match="max_local_workspace_bytes"):
        run(3, max_local_workspace_bytes=1)
    for enabled in (True, False):
        r = glc.local_product(m, order=3, limits=dict(matrix_free_vacuum=enabled)).run()
        assert bool(r["matrix_free_vacuum_solves"]) is enabled
        assert r.energy_per_cell.coefficients == pytest.approx(ref)


def _inventory(route, limits):
    if route in ("rational", "exact_graphs") and not glc.has_exact:
        pytest.skip("requires exact arithmetic")
    if route == "quad" and not glc.has_quad:
        pytest.skip("requires quad")
    m = glc.model()
    classical = route in ("classical", "renormalized")
    a = m.add_spin(glc.classical_spin(3) if classical else .5)
    m.add_exchange(a, a, [1], 1)
    if route == "nlce":
        return glc.nlce(m, order=3, betas=[0, 1], limits=limits).run(threads=1)["increments"]
    kw = {"graphs": dict(algorithm="abstract_graphs"),
          "exact_graphs": dict(algorithm="abstract_graphs", arithmetic="rational"),
          "local": dict(backend="local"), "rational": dict(arithmetic="rational"),
          "classical": dict(algorithm="clusters"), "renormalized": dict(algorithm="renormalized"),
          "quad": dict(arithmetic="quad")}.get(route, {})
    c = glc.high_temperature(m, order=4, limits=limits, **kw)
    return c.run(threads=1)["series"]


@pytest.mark.parametrize("route", ["spin", "graphs", "exact_graphs", "local", "classical",
                                  "renormalized", "nlce", "quad", "rational"])
def test_cluster_count_independent_of_memory(route):
    baseline = _inventory(route, {})
    assert _inventory(route, {"max_clusters": None}) == baseline
    largest = (1 << (8 * ctypes.sizeof(ctypes.c_size_t))) - 1
    assert _inventory(route, {"max_clusters": largest}) == baseline
    with pytest.raises(ValueError, match="max_clusters"):
        _inventory(route, {"max_clusters": largest + 1})
    with pytest.raises((ValueError, RuntimeError), match="max_clusters"):
        _inventory(route, {"max_clusters": 1})
    with pytest.raises((ValueError, RuntimeError), match="max_support_workspace_bytes|workspace budget"):
        _inventory(route, {"max_clusters": 10**9, "max_support_workspace_bytes": 1})


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.5, "500000"])
def test_invalid_cluster_limit(bad):
    with pytest.raises(ValueError, match="max_clusters"):
        _inventory("spin", {"max_clusters": bad})


def test_default_inventory_past_old_cutoff():
    # Use translations only, so the count is independent of spglib.
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    request = dict(model=dict(dimension=2, sites=[dict(twice_spin=1)],
                              bonds=[dict(a=0, b=0, delta=d, J=identity)
                                     for d in ([1, 0], [0, 1], [1, -1])]),
                   expansion=dict(kind="high_temperature", order=8, algorithm="clusters"),
                   observable=dict(kind="spin", direction=[0, 0, 1], weights=[1]),
                   symmetry=dict(enabled=False))
    r = glc.run(dict(request, limits=dict(threads=1)))
    assert r["cluster_count"] == 130252
    assert 0 < r["enumeration"]["inventory_peak_bytes"] < 64 << 20
    assert "max_clusters" not in r["input"]["limits"]
    with pytest.raises(RuntimeError, match="max_clusters"):
        glc.run(dict(request, limits=dict(max_clusters=100000, threads=1)))
    limits = dict(threads=4 if glc.has_openmp else 1, max_clusters=r["cluster_count"])
    assert glc.run(dict(request, limits=limits))["series"] == r["series"]
