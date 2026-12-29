"""Charge-resolved thermal traces versus independently shifted Hamiltonians."""
import math

import pytest
import glc


def columns(result):
    return {(n, entry["quantity"], entry["a"], entry["b"]):
            [complex(*z) for z in entry["values"]]
            for n, rows in zip(result.orders, result["increments"]) for entry in rows}


def compare(result, direct, tol=4e-12):
    expected = [columns(r) for r in direct]
    assert all(row.keys() == columns(result).keys() for row in expected)
    for key, row in columns(result).items():
        assert row == pytest.approx([z for ref in expected for z in ref[key]], rel=tol, abs=tol)


def chain(field=0, spin=.5, *, order=5, betas=(0, .4, 2.5), **kwargs):
    m = glc.model(field=[0, 0, field], mu_b=1)
    a = m.add_spin(spin)
    m.add_exchange(a, a, [1], [[1, 0, 0], [0, 1, 0], [0, 0, -.37]])
    c = glc.nlce(m, order=order, betas=betas, **kwargs)
    c.add_observable("Z", glc.spin("z"))
    return c


@pytest.mark.parametrize("spin,n", [(.5, 6), (1, 4), (1.5, 3)])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("precision", ["floating", "double"])
def test_charge_transport(spin, n, stream, precision, tmp_path):
    shifts = [.17, -1.33, 0., .17]
    limits = dict(nlce_sector_streaming=stream, nlce_plan_sectors=True)
    opts = dict(spin=spin, order=n, arithmetic=precision, limits=limits)
    c = chain(**opts)
    base = c.plan(threads=1)
    c.set_charge_sweep("Z", shifts)
    plan = c.plan(threads=1)
    assert plan["plan"]["charge_sweep"] == dict(source="Z", shifts=4, betas_per_shift=3,
                                                method="conserved_labels")
    for a, b in zip(base.orders, plan.orders):
        assert a["solves"] == b["solves"]
        assert a.get("sector_dimensions") == b.get("sector_dimensions")
    r = c.run(threads=1)
    row = r.plan.orders[-1]
    assert row["reused_states"] and row["label_solves"] == 1
    assert bool(row.get("sector_streams")) == stream
    assert r.charge_name == "Z"
    assert r.betas == (0, .4, 2.5)*4
    assert r.charge_shifts == tuple(x for x in shifts for _ in range(3))
    compare(r, [chain(x, **opts).run(threads=1) for x in shifts])
    if glc.has_openmp:
        assert columns(c.run(threads=3)) == columns(r)
    r.save(tmp_path / "out.json")
    loaded = glc.NLCEResult.load(tmp_path / "out.json")
    assert loaded.charge_shifts == r.charge_shifts and columns(loaded) == columns(r)
    assert loaded.expectation("Z").at_order(n) == r.expectation("Z").at_order(n)
    data = loaded.to_dict()
    data["input"]["expansion"]["charge_sweep"]["shifts"].pop()
    with pytest.raises(ValueError, match="charge sweep"):
        glc.NLCEResult(data)


@pytest.mark.parametrize("scheme", [glc.sites(), glc.cells(), glc.bonds(), glc.rectangles()])
@pytest.mark.parametrize("reuse", [False, True])
def test_distinct_charge_assignments_and_cross_response(scheme, reuse):
    # Two disconnected chains have isomorphic Hamiltonians at the base
    # point. They see different shifted fields and different responses.
    def build(x):
        m = glc.model(mu_b=1)
        for i, g in enumerate([1, -2]):
            a = m.add_spin(.5, [.5*i], field=[0, 0, g*x])
            m.add_exchange(a, a, [1], .73)
        c = glc.nlce(m, expansion=scheme, order=3, temperatures=[1.8, .43],
                     limits={"nlce_weight_reuse": reuse}, symmetry=False)
        c.add_expectation({"M": glc.spin("z"), "Q": glc.spin("z", weights=[1, -2])})
        c.add_susceptibility("M", "Q")
        c.add_susceptibility("Q")
        return c
    shifts = [-.53, .62]
    c = build(0)
    c.set_charge_sweep("Q", shifts)
    r = c.run(threads=1)
    assert r.temperatures == (1.8, .43)*2
    compare(r, [build(x).run(threads=1) for x in shifts])
    assert any(r.susceptibility("M", "Q").at_order(3))


def test_cold_crossing_and_infinite_temperature():
    # No global unshifted Boltzmann factor for the excited states would survive.
    m = glc.model()
    a = m.add_local([[0, 0], [0, 20000]], {"N": [[0, 0], [0, 1]]})
    c = glc.nlce(m, order=1, betas=[1, 0])
    c.add_observable("N", glc.operator(a, "N"))
    c.set_charge_sweep("N", [0, 20000, 40000])
    r = c.run(threads=1)
    assert r.expectation("N", per="cell").at_order(1) == (0, .5, .5, .5, 1, .5)
    assert r.susceptibility("N", per="cell").at_order(1) == (0, 0, .25, 0, 0, 0)
    assert r.energy_per_cell.at_order(1) == (0, 10000, 0, 0, -20000, -10000)
    assert r.entropy(per="cell").at_order(1) == pytest.approx([0, math.log(2), math.log(2), math.log(2),
                                              0, math.log(2)])


@pytest.mark.parametrize("error", ["transverse", "tiny", "link", "secondary", "spatial",
                                   "time", "basis", "sectors", "batch"])
def test_sweep_refuses_before_ed(error):
    limits = {"basis": {"nlce_measurement_basis": True}, "sectors": {"sector_blocks": False},
              "batch": {"nlce_batch_columns": 1}}.get(error, {})
    m = glc.model(field=[1e-20 if error == "tiny" else 0, 0, .1])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1.)
    c = glc.nlce(m, order=3, betas=[1], limits=limits)
    c.add_observable("Q", glc.spin("x" if error == "transverse" else "z"))
    if error == "secondary":
        c.add_expectation("bad", glc.spin("y"))
    if error == "spatial":
        c.add_static_structure_factor({"z": glc.spin("z")})
    if error == "time":
        c.add_time_correlations({"z": glc.spin("z")}, times=[0, 1])
    c.set_charge_sweep("Q", [0, 1])
    data = c.request()
    if error == "link":
        data["model"]["bonds"][0]["J"][0][0] = 1.001
    for inspect in (True, False):
        data["expansion"]["plan_only"] = inspect
        with pytest.raises(ValueError, match="charge sweep"):
            glc.run(data, threads=1)


def test_sweep_shapes_and_budget():
    c = chain()
    for shifts in ([], [False], [math.inf], ["field"], [1j]):
        with pytest.raises(ValueError):
            c.set_charge_sweep("Z", shifts)
    with pytest.raises(ValueError):
        c.set_charge_sweep("other", [2])
    c.set_charge_sweep("Z", -.4)
    with pytest.raises(ValueError):
        c.set_charge_sweep("Z", .4)
    for what in ({"source": "unknown"}, {"shifts": []}, {"shifts": [True]}, {"field": [1]}):
        d = c.request()
        d["expansion"]["charge_sweep"].update(what)
        with pytest.raises(ValueError):
            glc.run(d, threads=1)
    d = c.request()
    d["expansion"]["charge_sweep"]["shifts"] = [1]*400
    d.setdefault("limits", {})["max_support_workspace_bytes"] = 16384
    with pytest.raises(ValueError, match="budget"):
        glc.run(d)
    base = chain()
    base.set_charge_sweep("Z", [1]*400)
    assert base.plan(threads=1).orders[-1]["workspace_bound_bytes"] == \
        c.plan(threads=1).orders[-1]["workspace_bound_bytes"]


@pytest.mark.parametrize("scheme", [glc.sites(), glc.bonds()])
def test_sweep_diagonal_interaction_strength(scheme):
    # Here the charge is a sum on edges, not an on-site number.
    def build(x):
        m = glc.model(field=[0, 0, .21])
        a = m.add_spin(1)
        def zz(j):
            return [[0, 0, 0], [0, 0, 0], [0, 0, j]]
        link = m.add_exchange(a, a, [1], zz(.75-x))
        c = glc.nlce(m, expansion=scheme, order=4, betas=[0, .25, 3])
        c.add_observable({"bond": glc.bond_operator(link.bond, zz(1)), "Z": glc.spin("z")})
        return c
    shifts = [-.25, .4, 1.25]
    c = build(0)
    c.set_charge_sweep("bond", shifts)
    compare(c.run(threads=2), [build(x).run(threads=1) for x in shifts])


def test_staggered_charge_in_pair_creation_model():
    # Pair creation changes total magnetization but conserves its difference.
    def build(x):
        m = glc.model(mu_b=1)
        a = m.add_spin(.5, [0], field=[0, 0, x])
        b = m.add_spin(1, [.5], field=[0, 0, -x])
        for dx in (0, -1):
            m.add_exchange(a, b, [dx], [[.8, .3, 0], [.3, -.8, 0], [0, 0, .23]])
        c = glc.nlce(m, order=4, betas=[.2, 2.3])
        c.add_observable("D", glc.spin("z", weights=[1, -1]))
        return c
    shifts = [-.125, .4375]
    c = build(0)
    c.set_charge_sweep("D", shifts)
    compare(c.run(threads=1), [build(x).run(threads=1) for x in shifts])
    c = build(0)
    c.add_observable("Z", glc.spin("z"))
    c.set_charge_sweep("Z", shifts)
    with pytest.raises(ValueError, match="charge sweep"):
        c.plan(threads=1)
