"""Dispatch, numerical limits and complete increment checks for equilibrium sweeps."""
import math
import random

import pytest
import glc


def same(a, b):
    for order, other in zip(a["increments"], b["increments"], strict=True):
        for row, ref in zip(order, other, strict=True):
            assert row.keys() == ref.keys()
            for key in row.keys() - {"values"}:
                assert row[key] == ref[key]
            for z, w in zip(row["values"], ref["values"], strict=True):
                assert complex(*z) == pytest.approx(complex(*w), abs=2e-13, rel=2e-13)


def chain(seed=50):
    rng = random.Random(seed)
    vector = lambda: [rng.uniform(-1, 1) for _ in range(3)]
    m = glc.model(field=vector())
    s = m.add_spin(.5)
    m.add_exchange(s, s, [1], [vector() for _ in range(3)])
    return m


def sweep(mode, grid, method, *, model=None, order=4, **kwargs):
    limits = kwargs.pop("limits", {}).copy()
    limits[f"nlce_{mode}_sum"] = method
    c = glc.nlce(model if model is not None else chain(), order=order,
                 betas=grid if mode == "kubo" else [.93], limits=limits, **kwargs)
    probes = {"x": glc.spin("x"), "y": glc.spin("y")}
    if mode == "time":
        probes["a"] = glc.onsite([[[.27j, .31], [.7j, -.6+.1j]]])
        c.add_time_correlations(probes, pairs=[("x", "a"), ("a", "x"), ("y", "y")], times=grid)
    else:
        c.add_observable(probes)
    return c


regular = [(i-55)*.017 for i in range(137)]
irregular = [0., -.8, .1298, .26, .26, -.0003, .8]*11
betas = [1e-12, .9, 0., 2., .03, 1e4, .9, .375] + [i/16 for i in range(64)]


@pytest.mark.parametrize("mode,grid,method,counter", [
    ("time", regular, "recurrence", "time_recurrence_sums"),
    ("time", irregular, "moments", "time_moment_sums"),
    ("time", regular, "auto", "time_moment_sums"),
    ("time", regular[:15], "auto", "time_recurrence_sums"),
    ("time", irregular[:6], "auto", "time_direct_sums"),
    ("kubo", betas, "regrouped", "kubo_regrouped_terms"),
    ("kubo", betas, "auto", "kubo_regrouped_terms"),
    ("kubo", betas[:5], "auto", "kubo_direct_terms"),
])
@pytest.mark.parametrize("backend,precision,batch,basis", [
    ("spin", "floating", 1, False), ("local", "double", 3, True)])
def test_native_routes(mode, grid, method, counter, backend, precision, batch, basis):
    opts = dict(model=chain(14+batch), backend=backend, arithmetic=precision,
                limits=dict(nlce_batch_columns=batch, nlce_measurement_basis=basis))
    ref = sweep(mode, grid, "direct", **opts).run(threads=1)
    assert ref.plan.orders[-1][mode + "_direct_sums"]
    c = sweep(mode, grid, method, **opts)
    assert c.plan()["plan"][mode + "_sum_request"] == method
    result = c.run(threads=2 if glc.has_openmp else 1)
    assert result.plan.orders[-1][counter]
    same(result, ref)
    assert c.run(threads=1)["increments"] == result["increments"]


@pytest.mark.parametrize("mode,grid,method", [
    ("time", regular, "moments"), ("time", regular, "recurrence"),
    ("kubo", betas, "regrouped")])
@pytest.mark.parametrize("solver", ["eigen", "mkl", "cuda"])
def test_dense_backends(solver, mode, grid, method):
    if solver == "cuda" and not glc.nlce_cuda_available():
        pytest.skip("CUDA device required")
    if solver == "mkl" and not glc.has_nlce_mkl:
        pytest.skip("oneMKL required")

    def run(which):
        return sweep(mode, grid, which, arithmetic="double", dense_solver=solver,
                     limits={"nlce_batch_columns": 2}).run(threads=1)

    r = run(method)
    if solver != "eigen":
        assert r.plan.orders[-1][solver + "_blocks"]
    same(r, run("direct"))


@pytest.mark.parametrize("mode,grid,method", [
    ("time", irregular, "moments"), ("kubo", betas, "regrouped")])
def test_bounded_memory_fallback(mode, grid, method):
    # A diagonal one-spin problem has no competing eigenvector workspace.
    m = glc.model(field=[0, 0, 2])
    m.add_spin(.5)

    def calc(route, **limits):
        return sweep(mode, grid, route, order=1, model=m, limits=limits)

    ref = calc("direct").run(threads=1)
    cap = ref.plan.orders[0]["workspace_bound_bytes"]
    assert calc(method).plan().orders[0]["workspace_bound_bytes"] > cap
    options = dict(max_local_workspace_bytes=cap)
    r = calc("auto", **options).run(threads=1)
    assert r.plan.orders[0][mode + "_direct_sums"]
    same(r, ref)
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        calc(method, **options).run(threads=1)


def test_phase_guards():
    for grid, method, message in [(irregular, "recurrence", "regular"),
                                  ([-1e10, 1e10]*60, "moments", "intervals")]:
        with pytest.raises((ValueError, RuntimeError), match=message):
            sweep("time", grid, method).run(threads=1)
        same(sweep("time", grid, "auto").run(threads=1),
             sweep("time", grid, "direct").run(threads=1))
    for grid in [[0.]*51, [1., -1., .5, -.25, 1.]]:
        same(sweep("time", grid, "moments").run(threads=1),
             sweep("time", grid, "direct").run(threads=1))


@pytest.mark.parametrize("d", [1e-9, 1., 1e9])
@pytest.mark.parametrize("method", ["direct", "regrouped", "auto"])
def test_kubo_cancellation(d, method):
    # Pauli X +/- r Z. The cross response changes sign at beta*d = 1.
    m = glc.model(field=[0, 0, d])
    m.add_spin(.5)
    r = math.sqrt(math.sinh(1))
    x = [0., 1.+1e-7, 1.-1e-7, 1., .125, .12499, 1e-12, 1e6, 1e20, 1., 20.]
    c = glc.nlce(m, order=1, betas=[b/d for b in x], limits={"nlce_kubo_sum": method})
    c.add_expectation({"u": glc.spin([2, 0, 2*r]), "v": glc.spin([2, 0, -2*r])})
    c.add_susceptibility("u", "v")
    result = c.run(threads=1)
    row = result.plan.orders[0]
    assert row["kubo_direct_terms"]
    assert bool(row["kubo_regrouped_terms"]) == (method != "direct")
    values = [v*d for v in result.susceptibility("u", "v").at_order(1)]
    expected = [2*math.tanh(b/2) - (b*r*r/math.cosh(b/2)**2 if b < 100 else 0) for b in x]
    assert values == pytest.approx(expected, abs=3e-14, rel=3e-14)
    assert values[1] > 0 > values[2]


@pytest.mark.parametrize("mode", ["time", "kubo"])
def test_sum_option_validation(mode):
    key = f"nlce_{mode}_sum"
    for bad in ["typo", 1, None]:
        with pytest.raises((ValueError, TypeError, RuntimeError), match=key):
            sweep(mode, [1, 2], bad).plan()
    with pytest.raises((ValueError, RuntimeError), match=key):
        glc.nlce(chain(), order=2, betas=[1.], limits={key: "direct"}).plan()

@pytest.mark.parametrize("basis", [True, False])
def test_both_sums_and_covariance(basis):
    # A single temperature can share the transition basis with a long
    # time grid. Each route must still get its own accumulators.
    def run(kubo, time):
        c = glc.nlce(chain(), order=4, betas=.7,
                     limits=dict(nlce_measurement_basis=basis, nlce_batch_columns=2,
                                 nlce_kubo_sum=kubo, nlce_time_sum=time))
        probes = {"x": glc.spin("x"), "y": glc.spin("y")}
        c.add_observable(probes)
        c.add_covariances()
        c.add_time_correlations(probes, times=irregular, pairs=[("x", "y"), ("y", "x")])
        return c.run(threads=1)

    r = run("regrouped", "moments")
    assert r.plan.orders[-1]["time_moment_sums"]
    assert r.plan.orders[-1]["kubo_regrouped_terms"]
    same(r, run("direct", "direct"))


def test_recurrence_corrects_supplied_coordinates():
    # A sub-threshold change in a time must survive phase propagation.
    grid = [k/32 for k in range(65)]
    grid[21] += 3.e-12
    m = glc.model(field=[0, 0, 1])
    m.add_spin(.5)
    r = sweep("time", grid, "recurrence", model=m, order=1).run(threads=1)
    ref = sweep("time", grid, "direct", model=m, order=1).run(threads=1)
    same(r, ref)
    expected = .25 * math.cos(grid[21])
    assert r.time_correlation("y").values[0][21].real == pytest.approx(expected, abs=2e-16)


def test_large_phases_stay_direct():
    m = glc.model(field=[0, 0, 1.e10])
    m.add_spin(.5)
    times = [0., 1.e8]*32
    r = sweep("time", times, "auto", model=m, order=1).run(threads=1)
    assert r.plan.orders[0]["time_direct_sums"]
    same(r, sweep("time", times, "direct", model=m, order=1).run(threads=1))
