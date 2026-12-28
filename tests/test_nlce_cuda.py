"""Backend selection and end-to-end checks for thermal NLCE on a GPU."""
import os
import random
import subprocess
import sys

import pytest

import glc


gpu = pytest.mark.skipif(not glc.nlce_cuda_available(), reason="CUDA device required")


def match(a, b):
    for rows, refs in zip(a["increments"], b["increments"], strict=True):
        for x, y in zip(rows, refs, strict=True):
            for key in (x.keys() | y.keys()) - {"values"}:
                assert x[key] == y[key]
            for v, w in zip(x["values"], y["values"], strict=True):
                assert complex(*v) == pytest.approx(complex(*w), rel=4e-12, abs=5e-13)


def make(solver, mode="spectrum", real=False, arithmetic="double", **limits):
    m = glc.model(field=[.1, 0 if real else .24, .29])
    sites = [m.add_spin(.5, [i/5]) for i in range(5)]
    for i, a in enumerate(sites):
        for b in sites[:i]:
            m.add_exchange(a, b, [0], [[.3, 0, 0], [0, -.1, 0], [0, 0, .24]])
    m.set_onsite(sites[-1], [[0, .17], [.17, 0]])
    stream = mode in ("density", "batch", "sectors")
    opts = dict(nlce_sector_streaming=stream, nlce_plan_sectors=stream, sector_blocks=stream)
    if mode in ("batch", "kubo", "time"):
        opts["nlce_batch_columns"] = 3
    c = glc.nlce(m, order=1, expansion=glc.cells(), arithmetic=arithmetic,
                 dense_solver=solver, limits=opts | limits,
                 betas=[.53] if mode == "time" else [0, .32, .32, 2.])
    ops = {"u": glc.spin([.2, -.51, .7], site=sites[0]), "y": glc.spin("y", site=sites[1])}
    if mode == "time":
        c.add_time_correlations(ops, times=[0, -.31, .31], pairs=[("y", "u"), ("u", "y")])
    elif mode not in ("spectrum", "sectors"):
        c.add_static_structure_factor(ops)
        if mode == "kubo":
            c.add_observable(ops)
    return c


def test_cpu_bypass_and_unavailable():
    cpu = make("cpu", nlce_cuda_min_dimension=1).run()
    match(cpu, make("eigen").run())
    assert cpu["plan"]["cuda_built"] == glc.has_nlce_cuda
    assert cpu["plan"]["cuda_vector_min_dimension"] == 1
    plan = make("auto").plan()["plan"]
    assert plan["cuda_min_dimension"] == 1536
    assert plan["cuda_vector_min_dimension"] == 1024
    assert not cpu["plan"]["orders"][0]["cuda_blocks"]
    assert "cuda_fallbacks" not in cpu["plan"]["orders"][0]
    assert glc.has_nlce_cuda or not glc.nlce_cuda_available()
    if not glc.nlce_cuda_available():
        for call in (make("cuda").plan, make("cuda").run):
            with pytest.raises(ValueError, match="dense_solver=cuda"):
                call()
        auto = make("auto", nlce_cuda_min_dimension=1).run()
        match(auto, cpu)
        assert not auto["plan"]["orders"][0]["cuda_blocks"]
        if glc.has_nlce_cuda:
            assert auto["plan"]["orders"][0]["cuda_fallbacks"]


def test_gpu_hidden_at_runtime():
    if not glc.has_nlce_cuda:
        pytest.skip("CUDA build required")
    subprocess.run([sys.executable, "-c", """
import glc
assert glc.has_nlce_cuda and not glc.nlce_cuda_available()
m = glc.model(field=[.1, .2, .3])
m.add_spin(.5)
r = glc.nlce(m, order=1, betas=[.2], arithmetic="double",
             limits={"nlce_cuda_min_dimension": 1}).run()
row = r["plan"]["orders"][0]
assert row["cuda_fallbacks"] and not row["cuda_blocks"]
"""], env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), check=True, timeout=60)


@pytest.mark.parametrize("key", ["nlce_cuda_min_dimension", "max_device_workspace_bytes"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_cuda_limits(key, value):
    with pytest.raises(ValueError):
        make("cpu", **{key: value}).plan()


def test_unsupported_modes_keep_cpu():
    r = make("auto", arithmetic="floating", nlce_cuda_min_dimension=1).run()
    assert not r["plan"]["orders"][0]["cuda_blocks"]
    with pytest.raises(ValueError, match="dense_solver=cuda"):
        make("cuda", arithmetic="floating").plan()
    m = glc.model(field=[.1, .2, .3])
    m.add_spin(.5)
    with pytest.raises(ValueError, match="dense_solver=cuda"):
        glc.nlce(m, order=1, ground_state=True, arithmetic="double", dense_solver="cuda").plan()


@gpu
@pytest.mark.parametrize("mode", ["spectrum", "sectors", "full", "density", "batch", "kubo", "time"])
@pytest.mark.parametrize("real", [True, False])
def test_thermal_paths(mode, real):
    c = make("cuda", mode, real)
    predicted = c.plan().orders[0]
    result = c.run()
    row = result["plan"]["orders"][0]
    assert row["cuda_blocks"] == row["dense_blocks"] and row["dense_blocks"]
    assert not row["mkl_blocks"] and not row.get("cuda_fallbacks")
    if mode in ("sectors", "density", "batch"):
        assert predicted["cuda_workspace_bytes"] == row["cuda_workspace_bytes"]
    routines = row["cuda_routines"]
    suffix = "N" if mode in ("spectrum", "sectors") else "V"
    blocks = sum(x["count"] for x in row["dense_blocks"])
    assert routines[("dsyevd_" if real else "zheevd_") + suffix] == blocks
    if mode == "density":
        assert row["density_solves"] == 1
        assert routines[("d" if real else "z") + "gemm_density"] == 4*blocks
    if mode in ("kubo", "time"):
        assert routines["zgemm_transitions"] > 1
    match(result, make("eigen", mode, real).run())
    if glc.has_nlce_mkl:
        match(result, make("mkl", mode, real).run())


@gpu
@pytest.mark.parametrize("mode", ["spectrum", "density", "kubo"])
def test_device_budget_retry(mode):
    # The cap includes both the solve and any resident product buffers.
    r = make("cuda", mode).run()
    row = r["plan"]["orders"][0]
    cap = row["cuda_workspace_bytes"]
    match(make("cuda", mode, max_device_workspace_bytes=cap).run(), r)
    too_small = make("cuda", mode, max_device_workspace_bytes=cap-1)
    if mode == "density":
        with pytest.raises(ValueError, match="max_device_workspace_bytes"):
            too_small.plan()
    with pytest.raises((RuntimeError, ValueError), match="max_device_workspace_bytes"):
        too_small.run()
    auto = make("auto", mode, max_device_workspace_bytes=1, nlce_cuda_min_dimension=1).run()
    failed = auto["plan"]["orders"][0]
    assert not failed["cuda_blocks"] and not failed.get("cuda_routines")
    assert failed["cuda_fallbacks"]["exceeds max_device_workspace_bytes"] >= 1
    match(auto, make("cpu", mode).run())


@gpu
def test_cutover_and_replay(tmp_path):
    for cutoff in (32, 33):
        r = make("auto", nlce_cuda_min_dimension=cutoff).run()
        row = r["plan"]["orders"][0]
        assert row["cuda_blocks"] == (row["dense_blocks"] if cutoff == 32 else [])
        assert r["plan"]["cuda_min_dimension"] == cutoff
        match(r, make("cpu").run())
        r.save(tmp_path / "r.json")
        match(r, glc.Result.load(tmp_path / "r.json"))


@gpu
@pytest.mark.parametrize("seed", [1, 11, 359])
def test_threaded_random_graphs(seed):
    rng = random.Random(seed)
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[.31, .14, .17])
    a = m.add_spin(.5)
    for delta in ([1, 0], [0, 1], [1, 1]):
        m.add_exchange(a, a, delta, [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(3)])
    def run(solver, threads):
        c = glc.nlce(m, order=4, betas=[0, .2, .73], dense_solver=solver,
                     arithmetic="double", limits={"nlce_batch_columns": 5})
        c.add_observable({"x": glc.spin("x"), "z": glc.spin("z")})
        c.add_covariances()
        return c.run(threads=threads)
    a = run("cuda", 1)
    assert all(x["cuda_blocks"] == x["dense_blocks"] for x in a["plan"]["orders"])
    match(a, run("eigen", 1))
    if glc.has_openmp:
        match(a, run("cuda", 4))


@gpu
@pytest.mark.parametrize("real", [True, False])
def test_negativity(real):
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1.)
    def solve(solver):
        c = glc.nlce(m, order=5, expansion=glc.cells(), betas=[0, .3, 2., 5.],
                     arithmetic="double", dense_solver=solver,
                     limits={"thermal_real_arithmetic": real})
        return glc.log_negativity(c, planes=[([1], .25)])
    a, b = solve("cuda"), solve("eigen")
    routines = a.plan.orders[-1]["cuda_routines"]
    assert all(("dsyevd_" if real else "zheevd_") + key in routines for key in "NV")
    for n in a.orders:
        assert a.at_order(n) == pytest.approx(b.at_order(n), abs=5e-13, rel=0)


@gpu
def test_cross_sector_transitions_and_product_only_retry():
    # Total Sz is conserved. A transverse probe connects distinct sectors
    # and therefore needs a much larger change of basis than any one solve.
    # CUDA 12.5 can need more than 256 KiB even for the smallest
    # eigensolve. Keep the full transition basis above that scratch size.
    sites_count = 9
    dimension = 1 << sites_count
    m = glc.model()
    sites = [m.add_spin(.5, [i/sites_count]) for i in range(sites_count)]
    for i in range(1, sites_count):
        m.add_exchange(sites[i-1], sites[i], [0], .6+.03*i)

    def run(solver, cap):
        c = glc.nlce(m, order=1, expansion=glc.cells(), dense_solver=solver,
                     arithmetic="double", betas=[0., .7, 3.2], limits={
                         "nlce_cuda_min_dimension": 1, "nlce_batch_columns": 7,
                         "max_device_workspace_bytes": cap})
        c.add_observable({"x": glc.spin("x", site=sites[2]), "z": glc.spin("z")})
        return c.run()

    cpu = run("cpu", 1)
    device = run("cuda", 1 << 23)
    row = device["plan"]["orders"][0]
    assert max(b["dimension"] for b in row["dense_blocks"]) < dimension
    assert row["cuda_routines"]["zgemm_transitions"] > 1
    match(cpu, device)
    small = dimension*dimension*16 - 1
    hybrid = run("auto", small)
    row = hybrid["plan"]["orders"][0]
    assert row["cuda_blocks"] and "zgemm_transitions" not in row["cuda_routines"]
    assert row["cuda_fallbacks"]["exceeds max_device_workspace_bytes"] >= 1
    match(cpu, hybrid)
    with pytest.raises((ValueError, RuntimeError), match="max_device_workspace_bytes"):
        run("cuda", small)
