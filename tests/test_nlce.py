"""Numerical cluster expansion. Counts are at each order per translation cell."""
import itertools
import json
import math
import os
import subprocess
from pathlib import Path

import glc
import pytest


def close(x, y):
    assert x == pytest.approx(y, abs=2e-13, rel=2e-13)


def square():
    cell = glc.unit_cell([1, 0], [0, 1])
    a = cell.add_site([0, 0])
    m = glc.model(cell, spin=0.5)
    m.add_exchange(glc.neighbours(cell), 1)
    return m, a


def corner_sharing(k, *, diagonal=False, extra=False):
    vs = ([[1, 0], [.5, math.sqrt(.75)]] if k == 3
          else [[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    cell = glc.unit_cell(*vs, coordinates="fractional")
    for i in range(k):
        cell.add_site([.5 if j == i-1 else 0. for j in range(k-1)])
    m = glc.model(cell, spin=.5)
    nn = glc.neighbours(cell)
    m.add_exchange(nn, [[0, 0, 0], [0, 0, 0], [0, 0, 1]] if diagonal else 1)
    if extra:
        m.add_exchange(glc.neighbours(cell, 2), .2)
    return m, nn


def counts(plan, field):
    return [r[field] for r in plan.orders]


def test_public_nlce_namespace():
    names = ("nlce", "sites", "cells", "bonds", "rectangles", "unit", "units",
             "tiles", "simplices", "NLCEPlan", "NLCEResult")
    for name in names:
        assert name in glc.__all__
        assert getattr(glc, name) is getattr(glc.experimental, name)


@pytest.mark.parametrize("grid", [{"temperatures": [1, 2]}, {"ground_state": True}])
def test_public_nlce_compatibility(grid, tmp_path):
    m = glc.model(field=[0, 0, 3])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1)
    old = glc.experimental.nlce(m, order=3, expansion=glc.experimental.bonds(), **grid)
    new = glc.nlce(m, order=3, expansion=glc.bonds(), **grid)
    assert old.request() == new.request()
    plan = new.plan()
    assert isinstance(plan, glc.NLCEPlan)
    saved = tmp_path / "plan.json"
    plan.save(saved)
    assert glc.experimental.NLCEPlan.load(saved).orders == plan.orders
    result = old.run()
    result.save(saved)
    for load in (glc.Result.load, glc.NLCEResult.load, glc.experimental.NLCEResult.load):
        read = load(saved)
        assert isinstance(read, glc.NLCEResult)
        assert read.energy.increments == result.energy.increments
    assert new.run().energy.increments == result.energy.increments


def test_square():
    m, a = square()
    for mode in [None, glc.sites(), glc.cells()]:
        p = glc.nlce(m, order=8, temperatures=1, expansion=mode).plan()
        assert counts(p, "translated") == [1, 2, 6, 19, 63, 216, 760, 2725]
        assert counts(p, "solves") == [1, 1, 1, 3, 4, 10, 19, 51]
        if p["plan"]["spatial_operations"] > 1:
            assert counts(p, "representatives") == [1, 1, 2, 5, 12, 35, 108, 369]
    p = glc.nlce(m, order=6, temperatures=1, expansion=glc.bonds()).plan()
    assert counts(p, "translated") == [1, 2, 6, 22, 88, 372, 1628]
    assert counts(p, "solves") == [1, 1, 1, 2, 4, 6, 14]
    u = glc.unit(links=[(a, a.at([1, 0])), (a, a.at([0, 1]))])
    p = glc.nlce(m, order=4, temperatures=1, expansion=glc.units([u])).plan()
    assert counts(p, "translated") == [1, 1, 3, 11, 44]
    assert counts(p, "solves") == [1, 1, 2, 6, 19]


@pytest.mark.parametrize("k", [3, 4])
def test_simplex_counts(k):
    # Rigol et al. Table IX and Schaefer et al. Table IV. No many-body ED.
    m, nn = corner_sharing(k)
    up = m.cell.sites
    down = [up[0]] + [a.at([-int(i == j) for j in range(k-1)])
                      for i, a in enumerate(up[1:])]
    plans = []
    for scheme in (glc.simplices(k, bonds=nn), glc.tiles(up, bonds=nn), glc.units([up, down])):
        p = glc.nlce(m, order=8, temperatures=1, expansion=scheme).plan()
        assert len(p.units) == 2
        assert p.unit_incidence == (2,)*k
        size = lambda n: {r["sites"]: r["translated"] for r in p.orders[n]["site_counts"]}
        assert size(6) == ({12: 1, 13: 93} if k == 3 else {18: 4, 19: 792})
        assert size(8) == ({16: 27, 17: 648} if k == 3 else {24: 414, 25: 16372})
        assert counts(p, "translated") == (
            [3, 2, 3, 6, 14, 36, 94, 250, 675] if k == 3
            else [4, 2, 4, 12, 44, 182, 796, 3612, 16786])
        assert counts(p, "solves") == ([1, 1, 1, 1, 2, 2, 5, 7, 15] if k == 3 else
                                        [1, 1, 1, 1, 2, 3, 6, 10, 24])
        assert counts(p, "largest_sites")[-1] == 8*(k-1)+1
        plans.append(p.orders)
    assert plans[0] == plans[1] == plans[2]


def test_kagome_thermal_loop():
    m, nn = corner_sharing(3, diagonal=True)
    grid = [0., .3, 1.25, 4, 10, 30]
    p = glc.nlce(m, order=6, betas=grid, expansion=glc.simplices(3, bonds=nn)).run()
    for i, beta in enumerate(grid):
        x = math.exp(-beta)
        l1 = math.log(2)+2/3*(beta/4+math.log((3+x)/4))
        l6 = l1+math.log1p(((1-x)/(3+x))**6)/3
        close([row[i] for row in p.log_partition().values], [math.log(2)]+[l1]*5+[l6])
        u1 = 2/3*(x/(3+x)-.25)
        cv1 = 2*beta**2*x/(3+x)**2
        t, dt, ddt = (1-x)/(3+x), 4*x/(3+x)**2, 4*x*(x-3)/(3+x)**3
        u6 = u1 - 2*t**5*dt/(1+t**6)
        cv6 = cv1 + 2*beta**2*((5*t**4-t**10)*dt**2/(1+t**6)**2+t**5*ddt/(1+t**6))
        close([row[i] for row in p.energy.values], [0]+[u1]*5+[u6])
        close([row[i] for row in p.heat_capacity().values], [0]+[cv1]*5+[cv6])
        close([row[i] for row in p.entropy().values], [math.log(2)]+[l1+beta*u1]*5+[l6+beta*u6])


def test_longer_range():
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1)
    m.add_exchange(a, a, [2], .4)
    p = glc.nlce(m, order=6, betas=1).plan()
    assert counts(p, "translated") == [1, 2, 4, 8, 16, 32]
    assert counts(p, "solves") == [1, 2, 3, 6, 10, 20]
    q = glc.nlce(m, order=6, betas=1, expansion=glc.rectangles()).plan()
    assert counts(q, "translated") == [1]*6
    m, nn = corner_sharing(3, extra=True)
    with pytest.raises(ValueError, match="uncovered"):
        glc.nlce(m, order=2, betas=1, expansion=glc.simplices(3, bonds=nn))
    p = glc.nlce(m, order=2, betas=1, expansion=glc.simplices(3, bonds=nn,
                 remaining="bonds")).plan()
    assert p["plan"]["residual_bonds"] == len(glc.neighbours(m.cell, 2))
    assert len(p.units) == p["plan"]["residual_bonds"]+2


def test_invalid_covers():
    m, a = square()
    for s in [glc.units([[a, a.at([1, 0])]]),
              glc.units([[a, a.at([1, 0]), a.at([2, 0])]]),
              glc.units([[a, a.at([0, 2])]]),
              glc.tiles([a, a.at([0, 2])], bonds=glc.neighbours(m.cell)),
              glc.units([[a, square()[1]]]),
              glc.tiles([a, a.at([1, 0]), a.at([0, 1]), a.at([1, 1])],
                       bonds=glc.neighbours(m.cell))]:
        with pytest.raises(ValueError):
            glc.nlce(m, betas=[1], order=3, expansion=s)
    disconnected = glc.unit(links=[(a, a.at([1, 0])), (a.at([2, 0]), a.at([2, 1]))])
    with pytest.raises((RuntimeError, ValueError), match="disconnected"):
        glc.nlce(m, betas=1, order=2, expansion=glc.units([disconnected])).plan()
    c = glc.unit_cell([1, 0], [.5, math.sqrt(.75)])
    a = c.add_site([0, 0])
    m = glc.model(c, spin=.5)
    m.add_exchange(glc.neighbours(c), 1)
    with pytest.raises(ValueError, match="2 owners"):
        glc.nlce(m, betas=1, order=1, expansion=glc.simplices(3, bonds=glc.neighbours(c)))
    p = glc.nlce(m, betas=1, order=4, expansion=glc.units([[a, a.at([1, 0]), a.at([0, 1])]])).plan()
    assert counts(p, "translated") == [1, 1, 3, 11, 44]


@pytest.mark.parametrize("ordering,expected", [
    ("area", [1, 2, 2, 3]), ("extent", [1, 3, 5, 7]), ("arithmetic", [1, 2, 3, 4, 5])])
def test_boxes(ordering, expected):
    m, _ = square()
    p = glc.nlce(m, order=4, betas=1, expansion=glc.rectangles(ordering=ordering)).plan()
    assert counts(p, "translated") == expected


@pytest.mark.parametrize("scheme", [glc.sites(), glc.bonds(), glc.cells(),
                                    glc.rectangles(), glc.rectangles(ordering="arithmetic")])
def test_interval_equivalence(scheme):
    m = glc.model(field=[.3, -.1, .2])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[.75, .1, -.15], [.2, .5, 0], [0, .3, -.12]])
    v = glc.nlce(m, order=4, betas=[0, .7, 3]).run()
    c = glc.nlce(m, order=4, betas=v.betas, expansion=scheme)
    r = c.run()
    for field in ("energy", "entropy", "log_partition", "heat_capacity"):
        x, y = getattr(v, field), getattr(r, field)
        if callable(x):
            x, y = x(), y()
        for i in range(4):
            close(x.values[i], y.values[i])


def test_dimer_and_noncommuting_channels():
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5, [.4])
    m.add_exchange(a, b, [0], 1)
    for sector, graph in itertools.product([False, True], repeat=2):
        c = glc.nlce(m, betas=[0, .5, 4, 80], order=2,
                    limits=dict(sector_blocks=sector, nlce_graphs=graph))
        c.add_observable("odd", glc.spin("z", weights=[1, -1]))
        c.add_covariances()
        r = c.run()
        for beta, chi, cov in zip(r.betas, r.susceptibility("odd", per="cell").values[-1],
                                  r.variance("odd", per="cell").values[-1]):
            x = math.exp(-beta)
            close(chi, 2*(1-x)/(1+3*x))
            close(cov, (1+x)/(1+3*x))
        assert r["plan"]["orders"][-1]["largest_sector"] == (1 if sector else 4)


def test_paramagnet_and_components():
    m = glc.model(field=[0, 0, 2])
    m.add_spin(.5)
    c = glc.nlce(m, order=0, expansion=glc.bonds(), betas=[.2, 0, 3, .2])
    c.add_expectation(glc.cartesian_spins(prefix=""))
    c.add_susceptibility("x")
    c.add_covariances()
    r = c.run()
    assert r.orders == (0,)
    assert r.plan.orders[0]["order"] == 0
    assert r.connected_correlation("y", "x") == r.correlation(1, 0, [0])
    assert r.connected_correlation("z", "z") == r.covariance("z", "z")
    assert all(isinstance(x, float) for x in r.variance("x").values[0])
    for i, b in enumerate(r.betas):
        close(r.variance("x").values[0][i], .25)
        close(r.expectation("z").values[0][i], .5*math.tanh(b))
        close(r.susceptibility("x").values[0][i], .25*math.tanh(b))
        close(r.covariance("x", "y").values[0][i], .25j*math.tanh(b))
        close(r.correlation(1, 0, [0]).values[0][i], -.25j*math.tanh(b))
    with pytest.raises(ValueError):
        r.susceptibility("z")

    data = r.to_dict()
    xx = next(row for row in data["increments"][0]
              if row["quantity"] == "covariance" and row["a"] == row["b"] == 0)
    xx["values"][0][1] = 1e-14
    close(glc.NLCEResult(data).variance("x").at_order(0)[0], .25)
    xx["values"][0][1] = .01
    with pytest.raises(ValueError, match="non-real diagonal"):
        glc.NLCEResult(data).variance("x")


def test_resources_and_validation():
    m, _ = square()
    for lim in ["max_states", "max_local_workspace_bytes", "max_support_workspace_bytes", "max_clusters"]:
        with pytest.raises((ValueError, RuntimeError), match="workspace|budget|order|clusters|max_states|byte"):
            glc.nlce(m, temperatures=1, order=4, limits={lim: 1}).run()
    for data in [{}, {"betas": [-1]}, {"betas": [0], "temperatures": [1]},
                 {"temperatures": []}, {"temperatures": [0]}, {"temperatures": [math.nan]}]:
        with pytest.raises(ValueError):
            glc.nlce(m, order=2, **data)
    with pytest.raises(ValueError):
        glc.nlce(m, order=2, temperatures=1, solver="lanczos")
    c = glc.nlce(m, order=2, temperatures=1)
    for extra in [{"arithmetic": "quad"}, {"field_order": 2}, {"excitations": True}]:
        cfg = c.request()
        cfg["expansion"].update(extra)
        with pytest.raises((ValueError, RuntimeError)):
            glc.run(cfg)
    with pytest.raises(ValueError):
        c.add_frequency_moments({"x": glc.spin("x")}, powers=[0])


def test_round_trip(tmp_path):
    m, _ = square()
    c = glc.nlce(m, order=3, temperatures=[.5, 1., .5])
    p = c.plan()
    f = tmp_path / "saved.json"
    p.save(f)
    assert glc.NLCEPlan.load(f).orders == p.orders
    r = c.run()
    r.save(f)
    saved = glc.Result.load(f)
    assert saved.energy == glc.NLCEResult.load(f).energy == r.energy
    assert saved.plan.orders == r["plan"]["orders"]
    assert counts(saved.plan, "translated") == counts(p, "translated")
    assert saved.plan.units == p.units
    assert saved.plan.unit_incidence == p.unit_incidence
    assert "increments" not in saved.plan and saved["backend"] == "nlce"
    saved.plan.save(f)
    assert glc.NLCEPlan.load(f).orders == saved.plan.orders
    f.write_text(json.dumps(glc.native_input(c.request())))
    assert glc.run(f).energy == r.energy
    if os.environ.get("GLC_TEST_BINARY"):
        result = subprocess.check_output([os.environ["GLC_TEST_BINARY"], "run", str(f)])
        assert json.loads(result)["increments"] == r["increments"]


def test_source_on_zero_link():
    m = glc.model(field=[0, 0, 1])
    a, b = m.add_spin(.5), m.add_spin(.5, [.25])
    link = m.add_exchange(a, b, [0], 0)
    for scheme, n in [(glc.sites(), 2), (glc.bonds(), 1), (glc.units([[a, b]]), 1)]:
        c = glc.nlce(m, order=n, expansion=scheme, betas=[0, 2, 5])
        c.add_expectation("Q", glc.bond_operator(link.bond, 1))
        r = c.run()
        q = r.expectation("Q", per="cell")
        close(q.at_order(n-1), [0, 0, 0])
        close(q.at_order(n), [(.5*math.tanh(.5*b))**2 for b in r.betas])


def test_cell_doubling_and_embedded_phases():
    # Physical q=0.173 in single-cell units, including the internal displacement.
    m = glc.model(field=[0., 0., .31])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1)
    d = glc.model(field=[0., 0., .31])
    a, b = d.add_spin(.5), d.add_spin(.5, [.5])
    d.add_exchange(a, b, [0], 1)
    d.add_exchange(b, a, [1], 1)
    for scheme, n in [(glc.sites(), 5), (glc.bonds(), 4)]:
        def solve(m, q):
            c = glc.nlce(m, expansion=scheme, order=n, betas=[0, .5, 3])
            c.add_observable({"x": glc.spin("x"), "y": glc.spin("y")})
            c.add_covariances()
            r = c.run()
            return [r.energy, r.variance("x", momentum=[q]),
                    r.covariance("x", "y", momentum=[q]), r.susceptibility("x")]

        for lhs, rhs in zip(solve(m, .173), solve(d, .346)):
            for x, y in zip(lhs.increments, rhs.increments):
                close(x, y)


def test_checkerboard_cover_counts():
    c = glc.unit_cell([1, 1], [1, -1], coordinates="fractional")
    a = c.add_site([0, 0])
    b = c.add_site([.5, .5])
    m = glc.model(c, spin=.5)
    m.add_exchange(glc.neighbours(c), 1)
    p = glc.nlce(m, expansion=glc.units([[a, b, a.at([1, 0]), b.at([0, -1])]]),
                order=4, temperatures=1).plan()
    assert counts(p, "translated") == [2, 1, 2, 6, 19]
    assert counts(p, "solves") == [1, 1, 1, 2, 5]


@pytest.mark.parametrize("field,weights,labels", [
    ([0, 0, .3], [1, 1], True),
    ([0, 0, .3], [1, -1], False),
    ([0, 0, .3], [1, 1+2**-49], False),
    ([1e-24, 0, .3], [1, 1], False),
])
def test_sector_scalar_certification(field, weights, labels):
    m = glc.model(field=field)
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], 1)
    m.add_exchange(b, a, [1], 1)

    def run(sectors):
        c = glc.nlce(m, order=5, betas=[.125, 2, 30], limits=dict(sector_blocks=sectors))
        c.add_observable("Q", glc.spin("z", weights=weights))
        return c.run()

    r, direct = run(True), run(False)
    assert (r["plan"]["orders"][-1]["label_solves"] > 0) == labels
    for prop in (lambda p: p.energy, lambda p: p.expectation("Q"),
                 lambda p: p.susceptibility("Q")):
        for x, y in zip(prop(r).values, prop(direct).values):
            close(x, y)


def test_memory_uses_charge_components():
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1)
    c = glc.nlce(m, order=7, temperatures=1, limits={"max_local_workspace_bytes": 400000})
    c.add_observable("Q", glc.spin("z"))
    p = c.plan()
    assert p.orders[-1]["workspace_bound_bytes"] > 400000
    r = c.run()
    assert r["plan"]["peak_batch_estimate_bytes"] <= 400000
    assert r["plan"]["orders"][-1]["label_solves"] == 1
    c.add_covariances()
    spatial = c.run()
    row = spatial["plan"]["orders"][-1]
    assert row["streamed_solves"] == 1
    assert row["largest_streamed_component"] == 35
    assert spatial["plan"]["peak_batch_estimate_bytes"] <= 400000
    ref = glc.nlce(m, order=7, temperatures=1, limits={"sector_blocks": False})
    ref.add_observable("Q", glc.spin("z"))
    ref.add_covariances()
    dense = ref.run()
    for k in [0, .217, .5]:
        close(spatial.variance("Q", momentum=[k]).at_order(7),
              dense.variance("Q", momentum=[k]).at_order(7))
    close(spatial.susceptibility("Q").at_order(7), r.susceptibility("Q").at_order(7))


def test_diagonal_label_probe_and_constant_shift():
    def solve(enabled, shift):
        m = glc.model(field=[0, 0, .4])
        a = m.add_spin(.5)
        m.set_onsite(a, [[shift, 0], [0, shift]])
        m.add_exchange(a, a, [1], [[0, 0, 0], [0, 0, 0], [0, 0, .8]])
        c = glc.nlce(m, order=5, betas=[0, 1e-9, .8, 11], limits=dict(sector_blocks=enabled))
        c.add_observable("z", glc.spin("z"))
        c.add_covariances()
        return c.run()

    r, s = solve(True, 0), solve(False, 2)
    assert all(row["label_solves"] == 1 for row in r["plan"]["orders"])
    for n in r.orders:
        close(s.energy.at_order(n), [x+2 for x in r.energy.at_order(n)])
        close(s.log_partition().at_order(n), [x-2*b for x, b in zip(r.log_partition().at_order(n), r.betas)])
        for f in (lambda p: p.heat_capacity(), lambda p: p.entropy(),
                  lambda p: p.susceptibility("z"), lambda p: p.variance("z", momentum=[.28])):
            close(f(r).at_order(n), f(s).at_order(n))


def test_ordered_nonhermitian_ladder_operators():
    m = glc.model()
    a = m.add_local([[0, 0], [0, 1]], {"u": [[0, 1], [0, 0]], "d": [[0, 0], [1, 0]]})
    c = glc.nlce(m, order=1, betas=[0, .5, 3])
    c.add_static_structure_factor({"u": glc.operator(a, "u"), "d": glc.operator(a, "d")},
                                  momenta=[[.125]])
    r = c.run()
    assert r.momenta == ((.125,),)
    p = [1/(1+math.exp(b)) for b in r.betas]
    close(r.variance("u", per="cell").values[0], p)
    close(r.variance("d", per="cell").values[0], [1-x for x in p])
    close(r.covariance("u", "d", per="cell").values[0], [0]*3)
    c.add_observable("invalid", glc.operator(a, "u"))
    with pytest.raises((RuntimeError, ValueError), match="Hermitian"):
        c.run()


@pytest.mark.skipif(not glc.has_exact, reason="rational arithmetic disabled")
def test_exact_square_thermal_limit():
    m, _ = square()
    high = glc.high_temperature(m, order=6, arithmetic="rational")
    high.add_observable("z", glc.spin("z"))
    series = high.run()
    # Evaluate independent Taylor data at small beta. The missing terms
    # start at beta**7 for log Z and beta**6 for energy and susceptibility.
    for scheme, n in [(glc.sites(), 7), (glc.bonds(), 6)]:
        c = glc.nlce(m, expansion=scheme, order=n, betas=[0, .001, .005, .01])
        c.add_observable("z", glc.spin("z"))
        r = c.run()
        for target, actual, offset in [(series.log_partition(), r.log_partition(), math.log(2)),
                                       (series.energy, r.energy, 0),
                                       (series.susceptibility("z"), r.susceptibility("z"), 0)]:
            close(actual.at_order(n), [offset+sum(float(x)*b**i
                   for i, x in enumerate(target.coefficients)) for b in r.betas])


def test_native_unit_validation_and_limits():
    m, nn = corner_sharing(3)
    c = glc.nlce(m, expansion=glc.simplices(3, bonds=nn), order=2, temperatures=[1])
    cfg = c.request()
    us = cfg["expansion"]["scheme"]["units"]
    cfg["expansion"]["scheme"]["units"] = [us[0], us[0]]
    with pytest.raises((RuntimeError, ValueError), match="multiple translated owners"):
        glc.run(cfg)
    for kwargs in [dict(expansion=glc.cells(), order=0), dict(expansion=glc.sites(), order=0),
                   dict(expansion=glc.rectangles(), order=0)]:
        with pytest.raises(ValueError, match="positive"):
            glc.nlce(m, betas=1, **kwargs)
    cfg = c.request()
    cfg["limits"] = {"unknown_limit": 1000}
    with pytest.raises((RuntimeError, ValueError), match="unsupported"):
        glc.run(cfg)


@pytest.mark.skipif(not glc.has_openmp, reason="parallel workers disabled")
@pytest.mark.parametrize("columns", [None, 3])
def test_parallel_reassembly(columns):
    m, _ = square()
    c = glc.nlce(m, order=5, betas=[0., .7, 3.], expansion=glc.bonds(),
                limits={} if columns is None else {"nlce_batch_columns": columns})
    c.add_observable({"x": glc.spin("x"), "y": glc.spin("y")})
    c.add_covariances(momenta=[[0, 0], [.25, .375]])
    sequential = c.run(threads=1)
    parallel = c.run(threads=3)
    assert sequential["increments"] == parallel["increments"]
    assert sequential["plan"]["orders"] == parallel["plan"]["orders"]


@pytest.mark.parametrize("spin,order", [(.5, 6), (1, 4)])
@pytest.mark.parametrize("transverse", [False, True])
def test_whole_component_reuse(spin, order, transverse):
    m = glc.model()
    a = m.add_spin(spin)
    m.add_exchange(a, a, [1], [[1, 0, 0], [0, 1, 0], [0, 0, .7]])

    def run(**limits):
        c = glc.nlce(m, order=order, betas=[0, .1, 2, 12], limits=limits)
        c.add_observable("z", glc.spin("z"))
        if transverse:
            c.add_observable({"x": glc.spin("x"), "y": glc.spin("y")})
            c.add_covariances(momenta=[[.217]])
        return c.run()

    r = run()
    last = r["plan"]["orders"][-1]
    assert last["reused_components"] == int(spin * order)
    assert last["max_generators"] == 2
    assert last["label_solves"] == int(not transverse)
    assert (sum(x["count"]*x["dimension"] for x in last["dense_blocks"]) +
            last["reused_states"] == (int(2*spin)+1)**order)
    for other in (run(nlce_pair_sectors=False), run(nlce_automorphisms=False),
                  run(sector_blocks=False, thermal_real_arithmetic=False)):
        assert not sum(d["reused_states"] for d in other["plan"]["orders"])
        for xs, ys in zip(r["increments"], other["increments"], strict=True):
            for x, y in zip(xs, ys, strict=True):
                assert x.keys() == y.keys()
                assert {k: v for k, v in x.items() if k != "values"} == {
                    k: v for k, v in y.items() if k != "values"}
                for vx, vy in zip(x["values"], y["values"], strict=True):
                    close(vx, vy)


def test_no_sector_pairing_broken_reversal():
    m = glc.model(field=[0, 0, 1e-25])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1)
    r = glc.nlce(m, order=5, temperatures=1).run()
    assert not any(row["reused_states"] for row in r["plan"]["orders"])


def test_independent_leaf_swaps():
    # Four pairs of exchange-equivalent leaves. Three commuting involutions
    # on two pairs can exhaust an early search without a subgroup check.
    m = glc.model(field=[0, 0, .2])
    a = m.add_spin(.5)
    for j in range(8):
        b = m.add_spin(.5, [(j+1)/10])
        m.add_exchange(a, b, [0], 1+j//2)
    c = dict(order=1, expansion=glc.cells(), temperatures=[.6, 3])
    r = glc.nlce(m, **c).run()
    assert r["plan"]["orders"][-1]["max_generators"] == 4
    direct = glc.nlce(m, **c, limits=dict(nlce_automorphisms=False)).run()
    close(r.energy.values[-1], direct.energy.values[-1])


@pytest.mark.parametrize("spin", [.5, 1, 1.5])
@pytest.mark.parametrize("blocks", [True, False])
def test_ground_polarized(spin, blocks, tmp_path):
    h = .75
    m = glc.model(field=[0, 0, h])
    m.add_spin(spin)
    c = glc.nlce(m, ground_state=True, order=2, limits=dict(sector_blocks=blocks))
    c.add_observable({k: glc.spin(k) for k in "xyz"})
    c.add_covariances()
    assert "ground" in c.describe()
    assert c.plan().orders[-1]["solves"] == 0
    r = c.run()
    assert r["ground_state"] and r["solver"] == "ground_ed"
    assert r.temperatures == (0.,) and r.betas == (math.inf,) and not r["betas"]
    assert "Infinity" not in json.dumps(r.to_dict(), allow_nan=False)
    close(r["plan"]["orders"][0]["min_cluster_gap"], h)
    assert "min_cluster_gap" not in r["plan"]["orders"][1]
    close(r.energy.at_order(2), [-h*spin])
    close(r.expectation("z").at_order(2), [spin])
    close(r.susceptibility("x").at_order(2), [spin/h])
    close(r.susceptibility("x", "y").at_order(2), [0])
    close(r.susceptibility("z").at_order(2), [0])
    close(r.covariance("x", "y").at_order(2), [1j*spin/2])
    close(r.covariance("y", "x").at_order(2), [-1j*spin/2])
    for read in (r.entropy, r.heat_capacity, r.log_partition):
        with pytest.raises(ValueError, match="ground"):
            read()
    path = tmp_path/"ground.json"
    r.save(path)
    loaded = glc.NLCEResult.load(path)
    assert loaded.ground_state and loaded.energy == r.energy


def test_ground_state_admission():
    m, _ = square()
    for opts in (dict(betas=0), dict(temperatures=1)):
        with pytest.raises(ValueError):
            glc.nlce(m, order=2, ground_state=True, **opts)
    with pytest.raises(TypeError):
        glc.nlce(m, order=2, ground_state=1)
    c = glc.nlce(m, order=2, ground_state=True)
    for bad in (dict(temperatures=[1]), dict(betas=[]), dict(solver="lanczos")):
        x = c.request()
        x["expansion"].update(bad)
        with pytest.raises((RuntimeError, ValueError)):
            glc.run(x)
    for scheme, grade in ((glc.sites(), 1), (glc.bonds(), 0)):
        with pytest.raises((RuntimeError, ValueError), match=f"ground state at order {grade}"):
            glc.nlce(m, order=2, expansion=scheme, ground_state=True).run()
    # Two individually nondegenerate spins have a singlet/triplet crossing.
    m = glc.model(field=[0, 0, 1])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1)
    with pytest.raises((ValueError, RuntimeError), match="ground state at order 2"):
        glc.nlce(m, order=2, ground_state=True).run()


def test_ground_only_vectors_and_thermal_limit():
    m = glc.model(field=[.25, -.39, 1.6])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[.5, .1, .2], [.3, .13, 0], [0, .2, .4]])
    probes = {k: glc.spin(k) for k in "xyz"}
    def run(response, **kw):
        c = glc.nlce(m, order=5, **kw)
        (c.add_observable if response else c.add_expectation)(probes)
        c.add_covariances()
        return c.run()
    full = run(True, ground_state=True)
    low = run(True, betas=80)
    single = run(False, ground_state=True)
    for n in full.orders:
        for f in [lambda r: r.energy, lambda r: r.expectation("y"),
                  lambda r: r.covariance("x", "z", momentum=[.21])]:
            close(f(full).at_order(n), f(single).at_order(n))
            close(f(full).at_order(n), f(low).at_order(n))
        close(full.susceptibility("z", "x").at_order(n), low.susceptibility("z", "x").at_order(n))


def test_ground_scalar_and_tiny_scale():
    for h in (5., 5e-25):
        m = glc.model(field=[0, 0, h])
        a = m.add_spin(.5)
        m.add_exchange(a, a, [1], h/5)
        c = glc.nlce(m, order=5, ground_state=True)
        c.add_observable("z", glc.spin("z"))
        r = c.run()
        assert r["plan"]["orders"][-1]["label_solves"] == 1
        close(r.energy.values[-1][0]/h, -.45)
        close(r.expectation("z").values[-1], [.5])
        close(r.susceptibility("z").values[-1], [0])


def test_ground_workspace_and_paired_minimum():
    # The unique ground state of the isolated dimer is a singlet. The
    # excited, reversed components still contribute to the response.
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], 1.)
    cfg = dict(ground_state=True, expansion=glc.cells(), order=1)
    c = glc.nlce(m, **cfg)
    c.add_observable("staggered", glc.spin("x", weights=[1, -1]))
    r = c.run()
    assert r["plan"]["orders"][0]["reused_states"] == 1
    close(r.energy.at_order(1), [-.375])
    close(r.susceptibility("staggered").at_order(1), [1.])
    with pytest.raises((ValueError, RuntimeError), match="workspace"):
        glc.nlce(m, **cfg, limits=dict(max_local_workspace_bytes=2000)).run()

    # Repeated lowest levels in different components cannot become a single
    # ground state after transport.
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], [[-.5, 0, 0], [0, -.5, 0], [0, 0, -1]])
    with pytest.raises((ValueError, RuntimeError), match="degenerate"):
        glc.nlce(m, **cfg).run()


@pytest.mark.parametrize("blocks", [True, False])
def test_ground_degeneracy_within_magnetization_sector(blocks):
    # For M=+1/2 the Heisenberg triangle has levels -0.95, -0.95, 0.55.
    # A single Krylov vector can see only one direction in the doublet.
    m = glc.model(field=[0, 0, .4])
    sites = [m.add_spin(.5, [j/3]) for j in range(3)]
    for j, a in enumerate(sites):
        m.add_exchange(a, sites[(j+1) % 3], [0], 1.)
    c = glc.nlce(m, expansion=glc.cells(), order=1, ground_state=True,
                limits=dict(sector_blocks=blocks))
    with pytest.raises((ValueError, RuntimeError), match="degenerate or unresolved"):
        c.run()
