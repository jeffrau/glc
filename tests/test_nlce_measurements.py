"""Thermal NLCE controls for the mixed-observable paths and memory estimates."""
import itertools
import math

import pytest

import glc


def same_increments(a, b):
    for left, right in zip(a["increments"], b["increments"], strict=True):
        for x, y in zip(left, right, strict=True):
            for k in ("quantity", "a", "b", "delta"):
                assert x[k] == y[k]
            for u, v in zip(x["values"], y["values"], strict=True):
                assert complex(*u) == pytest.approx(complex(*v), rel=2e-13, abs=2e-13)


def dimer(hx=0.):
    m = glc.model(field=[hx, 0, .37])
    a, b = m.add_spin(.5), m.add_spin(.5, [.4])
    m.add_exchange(a, b, [0], [[.7, .23, 0], [-.23, .7, 0], [0, 0, 1.1]])
    return m


@pytest.mark.parametrize("reverse,all_pairs", list(itertools.product([False, True], repeat=2)))
def test_cross_response_and_resolved_insertions(reverse, all_pairs):
    # A charged sum and a noncommuting partner with a nonzero cross response.
    m = dimer()
    channels = {"z": glc.spin("z"), "tilt": glc.spin([.4, -.1, .8], weights=[1., .2])}
    if reverse:
        channels = dict(reversed(channels.items()))

    def run(enabled):
        c = glc.nlce(m, order=1, expansion=glc.cells(), betas=[0., .23, 1.1, 6., .23],
                    limits={"sector_blocks": enabled})
        if all_pairs:
            c.add_observable(channels)
        else:
            c.add_expectation(channels)
            c.add_susceptibility("tilt", "z")
        c.add_covariances()
        return c.run()

    r = run(True)
    direct = run(False)
    same_increments(r, direct)
    row = r["plan"]["orders"][0]
    assert row["label_responses"] == (2 if all_pairs else 1)
    assert row["label_solves"] == 0
    assert not direct["plan"]["orders"][0]["label_responses"]
    cross = r.susceptibility("tilt", "z").values[0]
    assert abs(cross[2]) > .01
    for beta, chi, cov in zip(r.betas, cross, r.covariance("z", "tilt").values[0]):
        assert chi == pytest.approx(beta*cov, abs=2e-13)
    # A finite-q insertion must not inherit the uniform label.
    assert abs(r.variance("z", momentum=[.33]).values[0][2] -
               r.variance("z").values[0][2]) > .01
    if all_pairs:
        assert abs(r.susceptibility("tilt").values[0][2] -
                   1.1*r.variance("tilt").values[0][2]) > .001


@pytest.mark.parametrize("hx,weights,expected", [
    (0., [1., 1.], 1), (1e-24, [1., 1.], 0),
    (0., [1., 1+2**-49], 0), (0., [1., -1.], 0)])
def test_exact_certification_in_mixed_request(hx, weights, expected):
    def run(flag):
        c = glc.nlce(dimer(hx), expansion=glc.cells(), order=1, betas=[0, .3, 4],
                    limits={"sector_blocks": flag})
        c.add_expectation("x", glc.spin("x"))
        c.add_observable("q", glc.spin("z", weights=weights))
        return c.run()
    r = run(True)
    same_increments(r, run(False))
    assert r["plan"]["orders"][0]["label_responses"] == expected


def test_mixed_charge_reversal_and_graph_reuse():
    # Two equal Hamiltonians with different source assignments. Reusing
    # the spectrum must not reuse the wrong label decision.
    m = glc.model()
    a, b, c, d = [m.add_spin(.5, [i/4]) for i in range(4)]
    for left, right in ((a, b), (c, d)):
        m.add_exchange(left, right, [0], 1)

    def run(**limits):
        q = glc.nlce(m, order=2, symmetry=False, betas=[.3, 3], limits=limits)
        q.add_observable("q", glc.spin("z", weights=[1, 1, 1, -1]))
        q.add_expectation("x", glc.spin("x"))
        q.add_covariances()
        return q.run()

    r = run()
    row = r["plan"]["orders"][-1]
    assert row["solves"] == row["label_responses"] == 1
    assert row["reused_states"] > 0
    same_increments(r, run(sector_blocks=False, nlce_graphs=False))
    same_increments(r, run(nlce_pair_sectors=False))


def test_general_local_charge_and_changing_operator():
    m = glc.model()
    u = [[0, 1], [0, 0]]
    v = [[0, 0], [1, 0]]
    a = m.add_local([[.4, 0], [0, -.1]], {"u": u, "v": v})
    b = m.add_local([[.2, 0, 0], [0, -.4, 0], [0, 0, .8]],
                    {"u": [[0, 2, 0], [0, 0, 1], [0, 0, 0]],
                     "v": [[0, 0, 0], [2, 0, 0], [0, 1, 0]]}, position=[.4])
    m.add_product(a, "u", b, "v", [0], coefficient=.3j)
    m.add_product(b, "u", a, "v", [0], coefficient=-.3j)

    def run(flag):
        c = glc.nlce(m, expansion=glc.cells(), order=1, betas=[.1, .5, 2],
                    limits={"sector_blocks": flag, "nlce_batch_columns": 1 if flag else 20})
        c.add_observable("n", glc.onsite([[[0, 0], [0, 1]],
                                         [[0, 0, 0], [0, 1, 0], [0, 0, 2]]]))
        c.add_static_structure_factor({"up": glc.operator(a, "u"), "down": glc.operator(b, "v")})
        return c.run()

    r = run(True)
    assert r["plan"]["orders"][0]["label_responses"] == 1
    same_increments(r, run(False))


@pytest.mark.parametrize("columns", [1, 3, 5, 1024])
@pytest.mark.parametrize("kind", ["diagonal", "isotropic", "complex", "unsplit"])
def test_streamed_means_responses_and_ordered_covariances(kind, columns):
    field = [0, 0, 0.] if kind == "isotropic" else [0, 0, .36]
    m = glc.model(field=field)
    a = m.add_spin(.5)
    tensors = {"diagonal": [[0, 0, 0], [0, 0, 0], [0, 0, 1]],
               "complex": [[.8, .23, 0], [-.23, .8, 0], [0, 0, .3]]}
    m.add_exchange(a, a, [1], tensors.get(kind, 1.))

    def run(limit, blocks, graphs):
        limits = dict(nlce_batch_columns=limit, sector_blocks=blocks, nlce_graphs=graphs)
        c = glc.nlce(m, order=4, betas=[.17, 0., 1.2, 1.2, 80.], limits=limits)
        c.add_observable({axis: glc.spin(axis) for axis in "xyz"})
        c.add_covariances()
        return c.run()

    ref = run(1024, False, False)
    r = run(columns, kind != "unsplit", True)
    same_increments(r, ref)
    row = r["plan"]["orders"][-1]
    assert row["batch_columns"] == min(columns, 16)
    assert row["batched_solves"] == int(columns < 16)
    assert row["label_responses"] == (0 if kind == "unsplit" else 3)
    if kind != "isotropic":
        xy = r.covariance("x", "y", momentum=[.271]).values[-1][2]
        yx = r.covariance("y", "x", momentum=[.271]).values[-1][2]
        reverse = r.covariance("y", "x", momentum=[-.271]).values[-1][2]
        z = r.expectation("z").values[-1][2]
        # The spin commutator fixes the imaginary part without an amplitude threshold.
        assert z != 0.
        assert xy-reverse == pytest.approx(1j*z, abs=2e-13)
        assert xy == pytest.approx(yx.conjugate(), abs=2e-13)


@pytest.mark.parametrize("columns", [1, 3, 1024])
def test_streamed_labels_across_paired_components(columns):
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1.)

    def run(**limits):
        c = glc.nlce(m, order=5, betas=[0, .3, 9], limits=limits)
        c.add_observable("z", glc.spin("z"))
        return c.run()

    r = run(nlce_batch_columns=columns)
    same_increments(r, run(sector_blocks=False))
    row = r["plan"]["orders"][-1]
    assert row["reused_states"] > 0
    assert row["label_solves"] == row["label_responses"] == 1
    assert row["batch_columns"] == min(columns, 32)


def test_automatic_workspace_and_one_column_admission():
    m = glc.model(field=[0, 0, .4])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[0, 0, 0], [0, 0, 0], [0, 0, 1.]])

    def calculation(**limits):
        c = glc.nlce(m, order=7, betas=[0., .2, 1.], limits=limits)
        c.add_expectation({axis: glc.spin(axis) for axis in "xy"})
        c.add_covariances()
        return c

    full = calculation(nlce_batch_columns=1024).run()
    automatic = calculation().run()
    same_increments(automatic, full)
    large = full["plan"]["orders"][-1]["workspace_bound_bytes"]
    assert automatic["plan"]["orders"][-1]["workspace_bound_bytes"] < large
    assert automatic["plan"]["orders"][-1]["batched_solves"] == 1
    minimum = calculation(nlce_batch_columns=1).plan().orders[-1]["workspace_bound_bytes"]
    assert minimum < large/10
    for cap in (1, 1024):
        r = calculation(nlce_batch_columns=cap, max_local_workspace_bytes=minimum).run()
        assert r["plan"]["orders"][-1]["batch_columns"] == 1
        assert r["plan"]["peak_batch_estimate_bytes"] <= minimum
        same_increments(r, full)
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        calculation(max_local_workspace_bytes=minimum-1).run()
    # The same budget cannot pay for dense ED with the implicit diagonal path disabled.
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        calculation(max_local_workspace_bytes=minimum, sector_blocks=False).run()


def test_unmeasured_clusters_and_empty_local_insertion():
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], 1.)
    c = glc.nlce(m, order=2, betas=[0., 1.], limits={"nlce_batch_columns": 1})
    bare = c.run()
    assert all(row["batch_columns"] == 0 for row in bare["plan"]["orders"])
    c.add_static_structure_factor({"x": glc.spin("x", site=a)})
    r = c.run()
    assert r.energy.values == bare.energy.values
    assert r.variance("x", per="cell").values[-1][0] == pytest.approx(.25)


@pytest.mark.parametrize("cap", [0, -1, .5, True, "4"])
def test_invalid_batch_limit(cap):
    with pytest.raises((ValueError, RuntimeError, TypeError), match="nlce_batch_columns"):
        glc.nlce(dimer(), order=1, betas=[0], limits={"nlce_batch_columns": cap}).run()


def test_ground_state_has_no_thermal_batches():
    with pytest.raises((ValueError, RuntimeError), match="thermal only"):
        glc.nlce(dimer(), order=1, ground_state=True, limits={"nlce_batch_columns": 1}).run()


def test_nonhermitian_cross_covariance_keeps_phase_and_orientation():
    # B = i A + 2 A†. On a diagonal site the off-diagonal means vanish.
    m = glc.model()
    a = m.add_local([[0, 0], [0, 1]], {"a": [[0, 1], [0, 0]], "b": [[0, 1j], [2, 0]]})
    c = glc.nlce(m, order=1, betas=[0., .3, 2.5], limits={"nlce_batch_columns": 1})
    c.add_static_structure_factor({name: glc.operator(a, name) for name in "ab"})
    r = c.run()
    for i, beta in enumerate(r.betas):
        p = 1/(1+math.exp(beta))
        assert r.covariance("a", "b", per="cell").values[0][i] == pytest.approx(1j*p, abs=2e-14)
        assert r.covariance("b", "a", per="cell").values[0][i] == pytest.approx(-1j*p, abs=2e-14)

@pytest.mark.parametrize("columns", [1, 4, 128])
def test_streamed_shared_graph_operators_and_kubo_fallback(columns):
    # One canonical spectrum, inequivalent measurements on its embeddings.
    # One nonconserved self-response must retain the basis for the entire job.
    m = glc.model()
    a, b, c, d = [m.add_spin(2, [i/4]) for i in range(4)]
    for x, y in ((a, b), (c, d)):
        m.add_exchange(x, y, [0], 1.)
    def run(kubo=False, **limits):
        q = glc.nlce(m, order=2, betas=[0., .1, 5.], symmetry=False,
                    limits=dict(nlce_batch_columns=columns, **limits))
        q.add_observable("z", glc.spin("z"))
        q.add_expectation("x", glc.spin([1, .3, .7], weights=[.7, 1., -.2, .5]))
        q.add_susceptibility("z", "x")
        if kubo:
            q.add_susceptibility("x")
        q.add_covariances(momenta=[[.23]])
        return q.run()
    streamed = run()
    row = streamed["plan"]["orders"][-1]
    assert row["streamed_solves"] == row["solves"] == 1
    assert row["reused_states"] > 0
    assert row["largest_streamed_component"] == 5
    for flags in (dict(nlce_pair_sectors=False), dict(nlce_graphs=False),
                  dict(sector_blocks=False, nlce_graphs=False)):
        same_increments(streamed, run(**flags))
    full = run(True)
    assert full["plan"]["orders"][-1]["streamed_solves"] == 0
    same_increments(full, run(True, sector_blocks=False, nlce_graphs=False))


def test_streamed_estimate_and_guard():
    # The whole basis of this 256-state problem alone costs 2 MiB.
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], 1.)
    def run(cap, kubo=False, **flags):
        c = glc.nlce(m, order=8, betas=[0., .2, 2.], limits={
            "max_local_workspace_bytes": cap, "nlce_batch_columns": 1, **flags})
        c.add_expectation({"x": glc.spin("x"), "z": glc.spin("z")})
        c.add_covariances()
        if kubo:
            c.add_susceptibility("x")
        return c.run(threads=1)
    r = run(2**24)
    minimum = r["plan"]["peak_batch_estimate_bytes"]
    assert minimum < 2**21
    assert r["plan"]["orders"][-1]["largest_streamed_component"] == 70
    same_increments(r, run(minimum, nlce_sector_streaming=False))
    # The original component bound is strict on that route. Automatic
    # admission can now fit the same observables into a smaller budget.
    reduced = run(minimum-1)
    same_increments(r, reduced)
    assert reduced["plan"]["orders"][-1]["sector_streams"] == 1
    projected = reduced["plan"]["peak_batch_estimate_bytes"]
    assert projected < minimum
    same_increments(r, run(projected))
    for budget, kw in [(minimum-1, {"nlce_sector_streaming": False}),
                       (projected-1, {}), (minimum, {"sector_blocks": False}),
                       (minimum, {"kubo": True})]:
        with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
            run(budget, **kw)


@pytest.mark.skipif(not glc.has_openmp, reason="OpenMP required")
def test_parallel_streaming_and_budget():
    grid = glc.unit_cell([1, 0], [0, 1])
    grid.add_site([0, 0])
    m = glc.model(grid, spin=.5)
    m.add_exchange(glc.neighbours(grid), 1)
    c = glc.nlce(m, order=5, expansion=glc.bonds(), betas=[.2, 1., 4.],
                limits={"max_local_workspace_bytes": 200000})
    c.add_static_structure_factor({k: glc.spin(k) for k in "xyz"})
    single, multi = c.run(threads=1), c.run(threads=3)
    assert single["increments"] == multi["increments"]
    assert multi["plan"]["peak_batch_estimate_bytes"] <= 200000
    assert multi["plan"]["orders"][-1]["streamed_solves"] > 1


def test_long_grid_prefers_serial_measurement_when_smaller():
    # Two signatures on a tiny spectrum. Storing both sets of compensated
    # traces at once would exceed the unsplit serial plan.
    m = glc.model()
    a, b, c, d = [m.add_spin(.5, [i/4]) for i in range(4)]
    for x, y in ((a, b), (c, d)):
        m.add_exchange(x, y, [0], 1.)

    def calc(**limits):
        q = glc.nlce(m, order=2, betas=[i/10 for i in range(100)], symmetry=False, limits=limits)
        q.add_expectation("x", glc.spin("x", weights=[.7, 1., -.2, .5]))
        q.add_covariances()
        return q

    budget = calc().plan().orders[-1]["workspace_bound_bytes"]
    r = calc().run(threads=1)
    assert r["plan"]["orders"][-1]["streamed_solves"] == 0
    assert r["plan"]["peak_batch_estimate_bytes"] <= budget
    same_increments(r, calc(max_local_workspace_bytes=budget).run(threads=1))
    same_increments(r, calc(nlce_graphs=False, sector_blocks=False).run(threads=1))


def _weight_square():
    cell = glc.unit_cell([1, 0], [0, 1])
    cell.add_site([0, 0])
    model = glc.model(cell, spin=.5, field=[.12, -.23, 3.7])
    nn = glc.neighbours(cell)
    model.add_exchange(nn, [[.7, .08, -.13], [.08, .4, .03], [-.13, .03, .51]])
    return model, nn


@pytest.mark.parametrize("scheme,n", [
    (glc.sites(), 5), (glc.bonds(), 4), (glc.cells(), 5),
    (glc.rectangles(), 5), (glc.rectangles(ordering="extent"), 2),
    (glc.rectangles(ordering="arithmetic"), 3)])
@pytest.mark.parametrize("ground", [False, True])
@pytest.mark.parametrize("probe", ["none", "mean", "response"])
def test_linked_weights_independent_reductions(scheme, n, ground, probe):
    m, _ = _weight_square()

    def run(symmetry, graphs, reuse):
        cfg = {"ground_state": True} if ground else {"betas": [1.1, 0, .41, 3.2, .41]}
        c = glc.nlce(m, order=n, expansion=scheme, symmetry=symmetry, solver="ed",
                    limits=dict(nlce_graphs=graphs, nlce_weight_reuse=reuse), **cfg)
        if probe != "none":
            c.add_expectation({"z": glc.spin("z"), "y": glc.spin("y")})
        if probe == "response":
            c.add_susceptibility("y", "z")
            c.add_susceptibility("z")
        return c.run(threads=2 if reuse and glc.has_openmp else 1)

    # The first control has no spatial or isomorphism reduction at any stage.
    raw = run(False, False, False)
    assert all(x["weights"] == x["translated"] for x in raw["plan"]["orders"])
    for spatial, graphs, reuse in [(True, True, False), (True, False, True),
                                   (False, True, True), (True, True, True)]:
        result = run(spatial, graphs, reuse)
        same_increments(raw, result)
        for x, y in zip(raw["plan"]["orders"], result["plan"]["orders"], strict=True):
            assert x["translated"] == y["translated"]
            assert x["site_counts"] == y["site_counts"]
            assert y["weights"] <= x["weights"]
            assert y["subtractions"] <= x["subtractions"]
            if probe != "none":
                assert x["children"] == y["children"]


def test_triangular_multiplicities_and_workspace():
    cell = glc.unit_cell([1, 0], [.5, math.sqrt(.75)])
    cell.add_site([0, 0])
    m = glc.model(cell, spin=.5, field=[0, 0, .7])
    m.add_exchange(glc.neighbours(cell), 1.)

    def plan(**limits):
        c = glc.nlce(m, order=6, symmetry=True, betas=[0, .5, 2], limits=limits)
        c.add_expectation("m", glc.spin("z"))
        return c.plan().orders

    rows = plan()
    assert [x["translated"] for x in rows] == [1, 3, 11, 44, 186, 814]
    assert [x["weights"] for x in rows] == [1, 1, 2, 4, 8, 22]
    assert [x["subtractions"] for x in rows] == [0, 1, 4, 14, 47, 197]
    assert [x["children"] for x in rows] == [0, 6, 57, 434, 3063, 20838]
    old = plan(nlce_weight_reuse=False)
    assert old[-1]["weights"] == 814 and old[-1]["subtractions"] == 13590
    assert all(x["weights"] == x["solves"] for x in rows)
    if glc.has_spglib:
        assert [x["representatives"] for x in rows] == [1, 1, 3, 7, 22, 82]
    assert plan(max_support_workspace_bytes=1_000_000) == rows
    with pytest.raises((RuntimeError, ValueError), match="max_support_workspace_bytes"):
        plan(nlce_weight_reuse=False, max_support_workspace_bytes=1_000_000)


@pytest.mark.parametrize("probe,operations", [
    ("both", 8), ("x", 4), ("directed", 2), ("tiny", 2), ("named", 4)])
@pytest.mark.parametrize("scheme,n", [(glc.sites(), 4), (glc.bonds(), 3)])
def test_symmetry_respects_oriented_observables(probe, operations, scheme, n):
    m, nn = _weight_square()
    x, y = nn
    xy = .3 if probe == "directed" else 1.e-24
    directed = [[.3, xy, 0], [0, -.4, 0], [0, 0, .6]]
    if probe == "both":
        ops = {"b": glc.bond_operator(nn, 1.)}
    elif probe == "named":
        ops = {"b": glc.bond_operator(x, 1.), "c": glc.bond_operator(y, 1.)}
    else:
        ops = {"b": glc.bond_operator(x, 1. if probe == "x" else directed)}

    def run(symmetry, **limits):
        c = glc.nlce(m, expansion=scheme, order=n, betas=[0, .3, 1.5],
                    symmetry=symmetry, limits=limits)
        c.add_observable(ops)
        return c.run()

    optimized = run(True)
    if glc.has_spglib:
        assert optimized["plan"]["spatial_operations"] == operations
    same_increments(optimized, run(False, nlce_graphs=False))
    same_increments(optimized, run(True, nlce_weight_reuse=False))


def test_static_correlations_keep_orientations_and_phases():
    m, nn = _weight_square()

    def run(symmetry, **limits):
        c = glc.nlce(m, order=4, betas=[0, .2, .55], symmetry=symmetry, limits=limits)
        c.add_observable("x", glc.spin("x"))
        c.add_static_structure_factor({"x": glc.spin("x"), "y": glc.spin("y"),
                                       "b": glc.bond_operator(nn[0], 1.)})
        return c.run()

    result = run(True)
    assert all(x["weights"] == x["translated"] for x in result["plan"]["orders"])
    control = run(False, nlce_graphs=False, nlce_weight_reuse=False)
    same_increments(control, result)
    for probe in ("y", "b"):
        q = [.237, -.157]
        assert result.covariance("x", probe, momentum=q).values[-1] == pytest.approx(
            control.covariance("x", probe, momentum=q).values[-1], abs=2e-13, rel=2e-13)


@pytest.mark.parametrize("weights", [[1., 1.], [1., -1.], [1., 1.+2.**-49]])
@pytest.mark.parametrize("scheme,n", [(glc.sites(), 4), (glc.bonds(), 3)])
def test_identical_sublattices_keep_probe_channels(weights, scheme, n):
    cell = glc.unit_cell([1, 0], [0, 1], coordinates="fractional")
    cell.add_site([0, 0])
    cell.add_site([.5, .5])
    m = glc.model(cell, spin=.5, field=[.1, .2, .3])
    m.add_exchange(glc.neighbours(cell), .73)

    def solve(spatial, **limits):
        c = glc.nlce(m, expansion=scheme, order=n, betas=[0, .7, 2.3],
                    limits=limits, symmetry=spatial)
        c.add_observable({"a": glc.spin("z", weights=weights), "b": glc.spin("x")})
        return c.run()

    r = solve(True)
    first = r["plan"]["orders"][0]
    assert first["translated"] == 2
    assert first["solves"] == 1
    assert first["weights"] == (1 if weights[0] == weights[1] else 2)
    same_increments(r, solve(False, nlce_graphs=False))
    same_increments(r, solve(True, nlce_weight_reuse=False))


@pytest.mark.parametrize("scheme", [glc.sites(), glc.bonds()])
@pytest.mark.parametrize("same", [False, True])
def test_repeated_mixed_dimension_local_links(scheme, same):
    m = glc.model()
    x = [[0, 1], [1, 0]]
    y = [[0, 1j, 0], [-1j, 0, .1j], [0, -.1j, 0]]
    ops = []
    for j in range(2):
        a = m.add_local([[.12, 0], [0, -.12]], {"x": x}, position=[j/2])
        b = m.add_local([[1, 0, 0], [0, -.2, 0], [0, 0, .5]], {"y": y},
                        position=[j/2+.2])
        m.add_product(a, "x", b, "y", [0], coefficient=.3)
        m.add_product(b, "y", a, "x", [1], coefficient=.3)
        ops.append(glc.operator(a, "x", coefficient=1 if same or not j else -.31))

    def run(**limits):
        c = glc.nlce(m, order=3, expansion=scheme, betas=[0, .4, 1.2],
                    symmetry=False, limits=limits)
        c.add_observable("x", glc.components(ops))
        return c.run()

    result = run()
    same_increments(result, run(nlce_weight_reuse=False))
    same_increments(result, run(nlce_graphs=False, sector_blocks=False))
    first = result["plan"]["orders"][0]
    assert first["solves"] == 2 and first["weights"] == (2 if same else 3)


@pytest.mark.parametrize("scheme,n", [(glc.sites(), 3), (glc.bonds(), 2)])
def test_zero_links_and_independent_measurement_colors(scheme, n):
    m = glc.model(field=[0, 0, .93])
    sites = [m.add_spin(.5, [i/10]) for i in range(6)]
    links = [m.add_exchange(sites[i], sites[i+1], [0], 0.) for i in (0, 1, 3, 4)]
    op = glc.bond_operator([links[0].bond, links[1].bond, links[2].bond], 1.)

    def run(**limits):
        c = glc.nlce(m, order=n, expansion=scheme, betas=[0., .6, 2.1],
                    symmetry=False, limits=limits)
        c.add_observable("b", op)
        return c.run()

    r = run()
    assert r["plan"]["orders"][-1]["solves"] == 1
    assert r["plan"]["orders"][-1]["weights"] == 2
    same_increments(r, run(nlce_graphs=False, sector_blocks=False))


def test_large_site_plan_and_implicit_zero_link():
    # A single dense product on two six-spin blocks would need 512 MiB.
    # A declared zero link is still part of the geometry and can carry probes.
    m = glc.model()
    z = [[(.5 if i < 32 else -.5) if i == j else 0. for j in range(64)] for i in range(64)]
    a, b = [m.add_local(z, {"z": z}, position=[x]) for x in (0., .5)]
    m.add_product(b, "z", a, "z", [0], coefficient=0)
    q = glc.nlce(m, order=2, betas=[0., .5],
                limits={"max_local_workspace_bytes": 8*1024**2})
    q.add_expectation("zz", glc.product(m.cell.bond(a, b, [0]), "z", "z"))
    p = q.plan()
    assert p.orders[-1]["largest_dimension"] == 4096
    assert p["plan"]["operator_cache_bytes"] == 0
    r = q.run()
    assert r["plan"]["operator_cache_bytes"] < 1024**2
    assert r.expectation("zz", per="cell").at_order(2) == pytest.approx(
        [0., math.tanh(.25)**2/4], abs=2e-14)
