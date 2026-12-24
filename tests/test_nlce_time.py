"""Equilibrium time correlations, by ordered pair in an open-cluster NLCE."""
import cmath
from copy import deepcopy
import math

import pytest
import glc


def spin_field(h=1):
    m = glc.model(field=[0, 0, h])
    m.add_spin(.5)
    return m


def chain(exchange=1, field=None):
    m = glc.model(field=field) if field is not None else glc.model()
    a = m.add_spin(.5)
    link = m.add_exchange(a, a, [1], exchange)
    current = glc.bond_operator(link.bond, [[0, 1, 0], [-1, 0, 0], [0, 0, 0]])
    return m, current


def close(x, y, tol=2e-13):
    assert x == pytest.approx(y, abs=tol, rel=tol)


@pytest.mark.parametrize("beta", [0., .85, 40.])
@pytest.mark.parametrize("blocks", [True, False])
@pytest.mark.parametrize("backend", ["spin", "local"])
def test_single_spin_ordered_pairs(beta, blocks, backend):
    times = [.4, 0., -.4, 1.3, .4]
    c = glc.nlce(spin_field(2), betas=[beta], order=1, backend=backend,
                 limits=dict(sector_blocks=blocks, nlce_batch_columns=1))
    probes = {a: glc.spin(a) for a in "xyz"}
    c.add_expectation(probes)
    c.add_susceptibility("x")
    c.add_covariances()
    pairs = [("x", "y"), ("y", "x"), ("z", "z"), ("x", "x")]
    c.add_time_correlations(probes, times=times, pairs=pairs)
    r = c.run()
    assert r.times == tuple(times) and r.time_pairs == tuple(pairs)
    z = math.tanh(beta)
    close(r.susceptibility("x").at_order(1), (z/4,))
    close(r.expectation("z").at_order(1), (z/2,))
    xy = [complex(math.sin(2*t), z*math.cos(2*t))/4 for t in times]
    xx = [complex(math.cos(2*t), -z*math.sin(2*t))/4 for t in times]
    close(r.time_correlation("x", "y").at_order(1), xy)
    close(r.time_correlation("y", "x").at_order(1), [-v for v in xy])
    close(r.time_correlation("z").at_order(1), [(1-z*z)/4]*5)
    g = r.time_correlation("x")
    close(g.at_order(1), xx)
    assert g.times == tuple(times)
    close(g.real.at_order(1), [v.real for v in xx])
    close(g.imag.at_order(1), [v.imag for v in xx])
    for a, b in pairs:
        close(r.time_correlation(a, b).at_order(1)[1], r.covariance(a, b).at_order(1)[0])
    with pytest.raises(ValueError, match="unrequested"):
        r.time_correlation("z", "x")
    with pytest.raises(ValueError, match="per"):
        r.time_correlation("x", per="cluster")


@pytest.mark.parametrize("beta", [0., .12, 1., 4.])
def test_detailed_balance_and_kubo(beta):
    # The discrete Fourier sum separates exactly the two single-spin lines.
    times = [2*math.pi*n/16 for n in range(16)]
    c = glc.nlce(spin_field(), betas=beta, order=1)
    c.add_time_correlations({"x": glc.spin("x")}, times=times)
    c.add_observable("x", glc.spin("x"))
    r = c.run()
    curve = r.time_correlation("x").at_order(1)

    def line(omega):
        return sum(cmath.exp(1j*omega*t)*v for t, v in zip(times, curve))/len(times)

    close(line(-1), math.exp(-beta)*line(1))
    close(line(0), 0.)
    close(line(1)+line(-1), .25)
    close(sum(-math.expm1(-beta*w)/w*line(w) for w in [-1, 1]), r.susceptibility("x").at_order(1)[0])


def test_degenerate_elastic_weight_and_connected_mean():
    m = glc.model()
    # Off-diagonal transition in the degenerate multiplet plus an identity.
    a = m.add_local([[0, 0, 0], [0, 0, 0], [0, 0, 1]],
                    {"A": [[2, 1j, 0], [0, 2, 0], [0, 0, 2]]})
    beta = .7
    c = glc.nlce(m, order=1, betas=[beta])
    c.add_time_correlations({"A": glc.operator(a, "A")}, times=[0, .1, 100.])
    r = c.run()
    close(r.time_correlation("A", per="cell").at_order(1), [1/(2+math.exp(-beta))]*3)
    with pytest.raises(ValueError, match="per='cell'"):
        r.time_correlation("A")


@pytest.mark.parametrize("blocks", [False, True])
@pytest.mark.parametrize("columns", [1, 3, 64])
def test_chain_current_beta_zero_and_linked_covariance(blocks, columns):
    m, j = chain()
    probes = {"J": j, "x": glc.spin("x")}
    c = glc.nlce(m, betas=0, order=6,
                 limits=dict(sector_blocks=blocks, nlce_batch_columns=columns))
    c.add_time_correlations(probes, times=[0, -.13, .13])
    c.add_static_structure_factor(probes)
    r = c.run()
    # No current on a one-site cluster. Its infinite-T variance is 1/8 per link.
    close([v[0] for v in r.time_correlation("J").values], [0]+[1/8]*5)
    for name in probes:
        g = r.time_correlation(name)
        close([v[0] for v in g.increments], [v[0] for v in r.variance(name).increments])
        for zero, neg, pos in g.values:
            close(neg, pos.conjugate())
            close(pos.imag, 0.)
    close(r.time_correlation("x").values[-1], [.25]*3)
    with pytest.raises(ValueError, match="unrequested"):
        r.time_correlation("x", "J")


def test_component_label_pair_and_rescaling():
    m, _ = chain(field=[0, 0, -.37])
    probes = {"z": glc.spin("z"), "x": glc.spin("x")}
    results = []
    for blocks in [True, False]:
        c = glc.nlce(m, temperatures=[.3], order=6,
                     limits=dict(sector_blocks=blocks, nlce_batch_columns=2))
        c.add_time_correlations(probes, times=[-.51, 0, 1.34], pairs=[("z", "z"), ("x", "z")])
        c.add_static_structure_factor(probes)
        results.append(c.run())
    assert any(o["streamed_solves"] for o in results[0].plan.orders)
    for name in probes:
        for r in results:
            for g, eq in zip(r.time_correlation(name, "z").increments, r.covariance(name, "z").increments):
                close(g, eq*3)
        for a, b in zip(*(r.time_correlation(name, "z").increments for r in results)):
            close(a, b)


def test_serialization_and_missing_pairs(tmp_path):
    m, j = chain()
    c = glc.nlce(m, betas=.4, order=3, expansion=glc.bonds())
    c.add_time_correlations({"J": j, "z": glc.spin("z")}, times=[0, .12], pairs=[("z", "J")])
    r = c.run()
    assert r.time_pairs == (("z", "J"),)
    assert r.time_correlation("z", "J").orders == (0, 1, 2, 3)
    with pytest.raises(ValueError, match="unrequested"):
        r.time_correlation("J", "z")
    assert c.plan()["input"]["time_correlations"] == r["input"]["time_correlations"]
    f = tmp_path / "equilibrium.json"
    r.save(f)
    assert glc.Result.load(f).time_correlation("z", "J") == r.time_correlation("z", "J")
    assert glc.run(r["input"])["increments"] == r["increments"]
    for kind in ["short", "duplicate", "missing", "reverse"]:
        bad = deepcopy(r.to_dict())
        rows = bad["increments"][-1]
        row = next(item for item in rows if item["quantity"] == "time_correlation")
        if kind == "short":
            row["values"].pop()
        if kind == "duplicate":
            rows.append(row)
        if kind == "missing":
            rows.remove(row)
        if kind == "reverse":
            row["a"], row["b"] = row["b"], row["a"]
        with pytest.raises(ValueError, match="NLCE"):
            glc.NLCEResult(bad)


@pytest.mark.parametrize("kwargs", [dict(ground_state=True), dict(betas=[0, 1]), dict(temperatures=[1, 2])])
def test_one_thermal_point_only(kwargs):
    m = spin_field()
    c = glc.nlce(m, order=1, **kwargs)
    with pytest.raises(ValueError, match="equilibrium"):
        c.add_time_correlations({"x": glc.spin("x")}, times=[0])


@pytest.mark.parametrize("kwargs", [dict(times=[]), dict(times=[True]), dict(times=[math.inf]),
                                     dict(times=[math.nan]), dict(times=[1], pairs=[]),
                                     dict(times=[1], pairs=["xy"]), dict(times=1, pairs=[("x", "a")]),
                                     dict(times=[1], pairs=[("x", "x")]*2)])
def test_invalid_grids_pairs_and_no_partial_mutation(kwargs):
    c = glc.nlce(spin_field(), order=1, betas=1)
    before = c.request()
    with pytest.raises(ValueError):
        c.add_time_correlations({"x": glc.spin("x")}, **kwargs)
    assert before == c.request()


def test_reject_native_inputs_and_budget():
    m = spin_field()
    c = glc.nlce(m, order=1, betas=[0])
    probes = {"x": glc.spin("x")}
    c.add_time_correlations(probes, times=1)
    with pytest.raises(ValueError):
        c.add_time_correlations(probes, times=[1])
    assert "ordered pairs" in c.describe()
    q = c.request()["time_correlations"]
    unnamed = c.request()
    unnamed["time_correlations"]["probes"][0].pop("name")
    unnamed["time_correlations"]["pairs"] = [["spin", "spin"]]
    with pytest.raises((ValueError, RuntimeError), match="named time probe"):
        glc.run(unnamed)
    for change in [dict(times=[]), dict(times=[False]), dict(pairs=[]), dict(pairs=[["x", "bad"]]),
                   dict(pairs=[["x", "x"]]*2), dict(momenta=[[1]])]:
        req = c.request()
        req["time_correlations"].update(change)
        with pytest.raises((ValueError, RuntimeError)):
            glc.run(req)
    for other in [glc.nlce(m, ground_state=True, order=1), glc.nlce(m, betas=[0, 1], order=1),
                  glc.quench_nlce(m, initial=glc.spin_product([1, 0, 0]), times=[0], order=1),
                  glc.high_temperature(m, order=2)]:
        with pytest.raises((ValueError, RuntimeError)):
            glc.run(dict(other.request(), time_correlations=q))
    for limit in ["max_support_workspace_bytes", "max_local_workspace_bytes"]:
        c = glc.nlce(m, order=1, betas=1, limits={limit: 24000})
        c.add_time_correlations(probes, times=range(1000))
        with pytest.raises((ValueError, RuntimeError), match="workspace|byte|budget|limit"):
            c.run()


@pytest.mark.parametrize("scheme", [glc.sites(), glc.bonds(), glc.cells()])
def test_square_spatial_and_graph_reuse(scheme):
    cell = glc.unit_cell([1, 0], [0, 1])
    cell.add_site([0, 0])
    m = glc.model(cell, spin=.5, field=[0, .2, .5])
    links = glc.neighbours(cell)
    m.add_exchange(links, [[.8, 0, 0], [0, .5, 0], [0, 0, 1.1]])
    j = glc.bond_operator(links[0], [[0, .7, 0], [-.4, 0, 0], [0, 0, 1]])
    probes = {"x": glc.spin("x"), "j": j}
    pairs = [("j", "j"), ("x", "j"), ("j", "x")]
    def calculate(reduce, spatial):
        c = glc.nlce(m, expansion=scheme, order=4, betas=.81, symmetry=reduce,
                     limits=dict(nlce_weight_reuse=reduce, nlce_graphs=reduce,
                                 sector_blocks=reduce, nlce_batch_columns=2))
        c.add_time_correlations(probes, times=[-.5, 0, .5], pairs=pairs)
        if spatial:
            c.add_static_structure_factor(probes)
        return c.run(threads=2 if reduce and glc.has_openmp else 1)
    reference = calculate(False, True)
    r = calculate(True, False)
    for a, b in pairs:
        x, y = r.time_correlation(a, b), reference.time_correlation(a, b)
        for lhs, rhs, eq in zip(x.increments, y.increments, reference.covariance(a, b).increments):
            close(lhs, rhs)
            close(lhs[1], eq[0])
        close(x.values[-1][0], r.time_correlation(b, a).values[-1][2].conjugate())


def test_block_versus_spin_and_cell_normalization():
    block = glc.block()
    u, v = block.add_spin(.5), block.add_spin(.5, position=[.5])
    block.add_exchange(u, v, 1.)
    grouped = glc.model(field=[0, .1, .2])
    s = grouped.add_site(block)
    grouped.add_exchange(s[v], s[u], [1], .35)
    m = glc.model(field=[0, .1, .2])
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], 1.)
    m.add_exchange(b, a, [1], .35)
    results = []
    for model, scheme in [(grouped, glc.sites()), (m, glc.cells())]:
        c = glc.nlce(model, order=3, betas=.62, expansion=scheme)
        c.add_time_correlations({"x": glc.spin("x", weights=[1, -1]), "y": glc.spin("y")},
                                times=[0., .13, 1.2], pairs=[("x", "x"), ("x", "y")])
        results.append(c.run())
    for pair in results[0].time_pairs:
        for x, y, cell in zip(*(r.time_correlation(*pair).increments for r in results),
                              results[0].time_correlation(*pair, per="cell").increments):
            close(x, y)
            close([2*v for v in x], cell)


def test_beta_zero_derivatives_match_thermal_frequency_moments():
    m, _ = chain([[.4, .3, 0], [.3, -.2, 0], [0, 0, .7]], field=[.1, .3, -.5])
    probes = {"x": glc.spin("x"), "y": glc.spin("y")}
    series = glc.high_temperature(m, order=2)
    series.add_frequency_moments(probes, powers=[0, 1, 2])
    s = series.run()
    dt = .002
    c = glc.nlce(m, order=4, betas=0)
    c.add_time_correlations(probes, times=[-2*dt, -dt, 0., dt, 2*dt],
                            pairs=[("x", "x"), ("x", "y")])
    r = c.run()
    for a, b in r.time_pairs:
        z = r.time_correlation(a, b).at_order(4)
        deriv = [z[2], (z[0]-8*z[1]+8*z[3]-z[4])/(12*dt),
                 (-z[0]+16*z[1]-30*z[2]+16*z[3]-z[4])/(12*dt**2)]
        for k, val in enumerate(deriv):
            expected = (-1j)**k*s.frequency_moment(a, k, b).coefficients[0]
            close(val, expected, 1e-10)


@pytest.mark.parametrize("arithmetic", ["floating", "double"])
def test_cli_and_python_equilibrium(tmp_path, arithmetic):
    import json
    import os
    import subprocess

    if not os.environ.get("GLC_TEST_BINARY"):
        pytest.skip("CLI path not supplied")
    m, j = chain(field=[.1, .03, .15])
    c = glc.nlce(m, order=4, betas=.7)
    c.add_time_correlations({"J": j, "z": glc.spin("z")}, times=[0, -.1, .3],
                            pairs=[("J", "z"), ("z", "J"), ("J", "J")])
    path = tmp_path / "request.json"
    path.write_text(json.dumps(glc.native_input(c.request())))
    raw = subprocess.check_output([os.environ["GLC_TEST_BINARY"], "run", str(path),
                                   "--arithmetic", arithmetic])
    output = tmp_path / "result.json"
    output.write_bytes(raw)
    loaded = glc.Result.load(output)
    direct = glc.run(c.request(), threads=1, arithmetic=arithmetic)
    assert loaded["arithmetic"] == arithmetic
    assert loaded.time_pairs == direct.time_pairs
    for pair in loaded.time_pairs:
        for x, y in zip(loaded.time_correlation(*pair).increments,
                        direct.time_correlation(*pair).increments, strict=True):
            close(x, y)
