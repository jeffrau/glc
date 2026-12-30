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


spin_symmetry = pytest.mark.skipif(not glc.has_spglib, reason="spin rotations require spglib")


def _axial_square(spin=.5, breaking=0.):
    # Each directed bond has symmetric and antisymmetric terms. A quarter
    # turn relates the two axes, while a half turn reverses the bond.
    cell = glc.unit_cell([1, 0], [0, 1])
    a = cell.add_site([0, 0])
    m = glc.model(cell, spin=spin, field=[0, 0, 1.34])
    x = m.add_exchange(a, a, [1, 0], [[.5, .11, .07], [.11, .12, .06], [-.07, -.06, .24]])
    m.add_exchange(a, a, [0, 1], [[.12, -.11, -.06], [-.11, .5+breaking, .07], [.06, -.07, .24]])
    return m, x.bond


_no_reuse = dict(nlce_graphs=False, nlce_weight_reuse=False, sector_blocks=False)


@spin_symmetry
@pytest.mark.parametrize("scheme,order", [(glc.sites(), 4), (glc.bonds(), 3), (glc.cells(), 3),
                                            (glc.rectangles(), 4)])
@pytest.mark.parametrize("mode", ["thermal", "ground", "time", "uniform", "energy"])
def test_axial_measurements(scheme, order, mode):
    m, x = _axial_square()
    probes = {"s": glc.spin([.24, -.37, .61]),
              "b": glc.bond_operator(x, [[.23, .41, .14], [-.6, .45, .58], [.19, -.31, .33]])}

    def run(symmetry, **limits):
        options = dict(ground_state=True) if mode == "ground" else dict(
            betas=[.5] if mode == "time" else [0, .4, 2.])
        c = glc.nlce(m, order=order, expansion=scheme, solver="ed",
                     symmetry=symmetry, limits=limits, **options)
        if mode == "time":
            c.add_time_correlations(probes, times=[-.25, 0, .63],
                                    pairs=[("s", "b"), ("b", "s"), ("s", "s")])
        elif mode != "energy":
            c.add_expectation(probes)
            c.add_susceptibility("s", "b")
            if mode != "uniform":
                c.add_static_structure_factor(probes)
        return c.run(threads=1)

    ref = run(False, **_no_reuse)
    opt = run(dict(action="axial", require_reduction=True))
    assert opt["plan"]["spin_action"] == "axial"
    assert opt["plan"]["spatial_operations"] == 4
    assert opt["plan"]["orders"][-1]["solves"] < ref["plan"]["orders"][-1]["solves"]
    same_increments(opt, ref)
    if mode == "thermal":
        # Spatial reuse is independent of graph isomorphism.
        plain = run(dict(action="axial"), **_no_reuse)
        assert all(q["solves"] == q["representatives"] for q in plain["plan"]["orders"])
        same_increments(plain, ref)
        args = dict(momentum=[.147, -.239])
        assert opt.covariance("s", "b", **args).values[-1] == pytest.approx(
            ref.covariance("s", "b", **args).values[-1], abs=2e-13)


@spin_symmetry
def test_axial_arbitrary_spin_matrix_and_broken_exchange():
    # A single rank-mixing operator with no rotated partner in the request.
    op = glc.onsite([[[.1, .3j, .7], [-.3j, -.12, .6-.11j], [.7, .6+.11j, .9]]])

    def run(symmetry, breaking, **limits):
        m, _ = _axial_square(1, breaking)
        c = glc.nlce(m, order=3, betas=[.2, 1.2], symmetry=symmetry, limits=limits)
        c.add_observable("matrix", op)
        c.add_covariances()
        return c.run()
    for eps, count in [(0, 4), (1e-8, 2)]:
        r = run(dict(action="axial"), eps)
        assert r["plan"]["spatial_operations"] == count
        same_increments(r, run(False, eps, **_no_reuse))


@spin_symmetry
@pytest.mark.parametrize("action_name", ["axial", "spin_space"])
def test_rotated_local_frames_and_covering(action_name):
    # Four distinct local [111] axes. The oriented exchange is the pullback
    # of a cubic tensor. No lattice or phase conventions are built into NLCE.
    from math import sqrt
    np = pytest.importorskip("numpy")
    cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
    d = [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    sites = [cell.add_site([-.5*j for j in t]) for t in d]
    m = glc.model(cell, spin=.5)
    f = [[-2/sqrt(6), 0, 1/sqrt(3)], [1/sqrt(6), -1/sqrt(2), 1/sqrt(3)],
         [1/sqrt(6), 1/sqrt(2), 1/sqrt(3)]]
    frames = [np.diag(s) @ f for s in [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]]
    for i, j in itertools.combinations(range(4), 2):
        a, b = frames[i][:, 2], frames[j][:, 2]
        v = a-b
        tensor = .32*np.eye(3) + .41*np.outer(v, v) + .16*np.outer(a, b)
        exchange = frames[i].T @ tensor @ frames[j]
        m.add_exchange(sites[i], sites[j], [0, 0, 0], exchange.tolist())
        m.add_exchange(sites[i], sites[j], (np.array(d[j])-d[i]).tolist(), exchange.tolist())
    units = glc.units([sites, [s.at(t) for s, t in zip(sites, d)]])
    action = dict(action=action_name, frames=[x.tolist() for x in frames])

    def calc(n, symmetry, **limits):
        c = glc.nlce(m, expansion=units, order=n, betas=[.4], symmetry=symmetry, limits=limits)
        c.add_static_structure_factor({"u": glc.spin([.31, -.17, .57], weights=[1, 0, .2, -.4]),
                                       "v": glc.spin([-.42, .73, .15])})
        return c

    plan = calc(4, action).plan()["plan"]
    assert plan["spatial_operations"] == 48
    assert [r["solves"] for r in plan["orders"][1:]] == [1, 1, 1, 3]
    assert [r["translated"] for r in plan["orders"][1:]] == [2, 4, 12, 44]
    same_increments(calc(2, action).run(), calc(2, False, **_no_reuse).run())


@spin_symmetry
@pytest.mark.parametrize("frames,match", [
    ([], "one frame"), ([[[1]]], "3x3"), ([[[1, 0, 0], [0, 1, 0], [0, 0, -1]]], "right-handed"),
    ([[[1, 0, 0], [0, 1, 0], [0, .1, 1]]], "orthonormal")])
@pytest.mark.parametrize("action_name", ["axial", "spin_space"])
def test_rotated_invalid_frames(frames, match, action_name):
    m, _ = _axial_square()
    with pytest.raises(ValueError, match=match):
        glc.nlce(m, order=2, betas=[0], symmetry=dict(action=action_name, frames=frames)).plan()


@pytest.mark.parametrize("action_name", ["axial", "spin_space"])
def test_rotated_limits_and_scope(action_name):
    m, _ = _axial_square()
    def plan(model=m, **options):
        return glc.nlce(model, order=2, betas=[0], symmetry=dict(action=action_name, **options)).plan()
    assert plan(enabled=False)["plan"]["spatial_operations"] == 1
    state = glc.quench_nlce(m, initial=glc.spin_product([0, 0, 1]), times=[0], order=1)
    with pytest.raises(ValueError, match="initial states and cuts"):
        glc.run(dict(state.request(), symmetry=dict(action=action_name)))
    raw = glc.model()
    raw.add_local([[1, 0], [0, -1]], {})
    with pytest.raises(ValueError, match="physical spin"):
        plan(raw)
    if glc.has_spglib:
        for limit in ("max_bytes", "max_operations"):
            with pytest.raises((ValueError, RuntimeError), match=limit):
                plan(**{limit: 1})
    else:
        with pytest.raises(ValueError, match="spglib"):
            plan()


@spin_symmetry
@pytest.mark.parametrize("cache", [0, 1 << 20])
@pytest.mark.parametrize("action_name", ["axial", "spin_space"])
def test_rotated_reflection_permuted_block_and_factored_link(cache, action_name):
    # A mirror swaps the constituents. The pair dimension 9^2 exceeds
    # the dense operator cutoff. Both factors must use the block unitary.
    block = glc.block()
    a = block.add_spin(1, [-.11, .11])
    b = block.add_spin(1, [.11, -.11])
    block.add_exchange(a, b, .87)
    m = glc.model(glc.unit_cell([1, 0], [0, 1]))
    site = m.add_site(block, [0, 0])
    j = [[.43, .23, .17], [-.13, .25, .1], [-.11, -.09, .57]]
    mirror = [[j[x][y] for y in (1, 0, 2)] for x in (1, 0, 2)]
    link = m.add_exchange(site[a], site[b], [1, 0], j)
    m.add_exchange(site[b], site[a], [0, 1], mirror)

    def run(symmetry, **limits):
        c = glc.nlce(m, order=2, betas=[0, .31, 1.], symmetry=symmetry, limits=limits)
        c.add_expectation("x", glc.bond_energy([link]))
        c.add_static_structure_factor({"s": glc.spin([.2, .6, -.3], weights=[1, .3]),
                                       "b": glc.bond_energy([link])})
        return c.run()
    r = run(dict(action=action_name), kernel_cache_bytes=cache)
    assert r["plan"]["orders"][1]["solves"] == 1
    assert r["plan"]["spatial_operations"] == 2
    assert r["plan"]["factored_operators"]
    same_increments(r, run(False, **_no_reuse))


@spin_symmetry
@pytest.mark.parametrize("scheme", [glc.sites(), glc.bonds()])
@pytest.mark.parametrize("action_name", ["axial", "spin_space"])
def test_rotated_nonhermitian_and_site_frames(scheme, tmp_path, action_name):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(529)
    frames = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2)]
    for f in frames:
        f[:, 2] *= np.linalg.det(f)
    j = rng.normal(size=(3, 3))
    field = [.18, -.17, .92]
    m = glc.model()
    a, b = [m.add_spin(.5, [i/2], field=(f.T @ field).tolist()) for i, f in enumerate(frames)]
    for i, (left, right) in enumerate([(a, b), (b, a)]):
        m.add_exchange(left, right, [i], (frames[i].T @ (j+j.T) @ frames[1-i]).tolist())
    matrices = [(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2))).tolist() for _ in frames]

    def run(symmetry, **limits):
        c = glc.nlce(m, order=3, expansion=scheme, betas=[.35, 1.2], symmetry=symmetry, limits=limits)
        v = glc.spin([.2, .51, .74], weights=[.3, -.91])
        c.add_static_structure_factor({"u": glc.onsite(matrices), "v": v})
        c.add_observable("s", v)
        return c.run(threads=2 if symmetry and glc.has_openmp else 1)

    r = run(dict(action=action_name, frames=[f.tolist() for f in frames]))
    assert all(q["solves"] == 1 for q in r["plan"]["orders"])
    r.save(tmp_path / "rotated.json")
    replay = glc.NLCEResult.load(tmp_path / "rotated.json")
    same_increments(replay, run(False, **_no_reuse))
    same_increments(r, glc.run(replay["input"]))


def _tilted_square(anti, breaking=0., spin=.5):
    # Reflection across x=y exchanges two *directed* links. The required
    # spin map is an independent half turn, or a mirror that fixes the field.
    np = pytest.importorskip("numpy")
    n = np.array([2., -1., 2.])/3
    mirror = np.eye(3) - 2*np.outer(n, n)
    rotation = mirror if anti else -mirror
    field = [.6, 1.2, 0] if anti else (1.3*n).tolist()
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=field)
    a = m.add_spin(spin, [0, 0])
    j = np.array([[.52, .11, .07], [-.11, .12, .06], [.037, -.06, .24]])
    link = m.add_exchange(a, a, [1, 0], j.tolist())
    m.add_exchange(a, a, [0, 1], (rotation @ j @ rotation.T + breaking*np.eye(3)).tolist())
    return m, link.bond


@spin_symmetry
@pytest.mark.parametrize("anti", [False, True])
@pytest.mark.parametrize("scheme,n", [(glc.sites(), 4), (glc.bonds(), 3), (glc.cells(), 3),
                                      (glc.rectangles(), 4)])
@pytest.mark.parametrize("mode", ["thermal", "ground", "time", "uniform", "energy"])
def test_spin_space_images(anti, scheme, n, mode):
    m, x = _tilted_square(anti)
    probes = {"u": glc.spin([.24, -.37, .61]),
              "b": glc.bond_operator(x, [[.23, .41, .14], [-.6, .45, .58], [.19, -.31, .33]])}
    ordered = dict(probes, a=glc.onsite([[[.27j, .31], [.7j, -.6+.1j]]]))

    def calc(symmetry, **limits):
        opts = dict(ground_state=True) if mode == "ground" else dict(
            betas=[.73] if mode == "time" else [0, .4, 2.])
        c = glc.nlce(m, order=n, expansion=scheme, solver="ed",
                     symmetry=symmetry, limits=limits, **opts)
        if mode == "time":
            c.add_time_correlations(ordered, times=[.71, -.24, 0., .39],
                                    pairs=[("a", "b"), ("b", "u"), ("a", "a")])
        elif mode != "energy":
            c.add_expectation(probes)
            c.add_susceptibility("u", "b")
            if mode != "uniform":
                c.add_static_structure_factor(ordered)
        return c

    ref = calc(False, **_no_reuse).run()
    group = dict(action="spin_space", antiunitary=anti, require_reduction=True)
    r = calc(group).run(threads=2 if glc.has_openmp else 1)
    if mode != "energy":
        if mode in ("time", "thermal"):
            options = ({"nlce_time_sum": "moments"} if mode == "time" else
                       {"nlce_kubo_sum": "regrouped"})
            fast = calc(group, nlce_measurement_basis=True, **options).run(threads=1)
            count = "time_moment_sums" if mode == "time" else "kubo_regrouped_terms"
            assert any(row[count] for row in fast.plan.orders)
            same_increments(fast, ref)
        forced = calc(group, nlce_measurement_basis=True).run()
        assert any(row.get("measurement_basis_solves") for row in forced.plan.orders)
        same_increments(forced, ref)
        same_increments(calc(group, nlce_measurement_basis=False).run(), ref)
    plan = r["plan"]
    assert plan["spin_action"] == "spin_space"
    assert plan["spatial_operations"] == 2
    assert plan.get("antiunitary_operations", 0) == int(anti)
    assert plan["orders"][-1]["solves"] < ref["plan"]["orders"][-1]["solves"]
    same_increments(r, ref)
    if mode == "thermal":
        for other in ["fixed", "axial"] + (["spin_space"] if anti else []):
            assert calc(dict(action=other)).plan()["plan"]["spatial_operations"] == 1
        same_increments(calc(group, **_no_reuse).run(), ref)
        args = dict(momentum=[.147, -.239])
        for a, b in itertools.product(ordered, repeat=2):
            assert r.covariance(a, b, **args).values[-1] == pytest.approx(
                ref.covariance(a, b, **args).values[-1], abs=2e-13)


@spin_symmetry
@pytest.mark.parametrize("anti", [False, True])
def test_spin_space_broken_exchange(anti):
    m, _ = _tilted_square(anti, breaking=1e-8, spin=1)
    action = dict(action="spin_space", antiunitary=anti)
    def run(symmetry):
        c = glc.nlce(m, order=3, betas=[0, .73], symmetry=symmetry)
        c.add_static_structure_factor({"z": glc.spin("z")})
        return c.run()
    r = run(action)
    assert r["plan"]["spatial_operations"] == 1
    same_increments(r, run(False))
    with pytest.raises(ValueError, match="no .*symmetry"):
        run(dict(action, require_reduction=True))


@spin_symmetry
@pytest.mark.parametrize("anti", [False, True])
def test_spin_space_compact_blocks(anti):
    # Four spin halves force packed spin matrices. The pair has 256 states
    # and both the Hamiltonian and measured link have factored operators.
    np = pytest.importorskip("numpy")
    block = glc.block()
    spins = [block.add_spin(.5, [x, x]) for x in (-.2, -.1, .1, .2)]
    for a, b in zip(spins, spins[1:]):
        block.add_exchange(a, b, .31)
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, .47])
    s = m.add_site(block, [0, 0])
    mirror = np.diag([1 if anti else -1, -1, 1])
    j = np.array([[.43, .23, .17], [-.13, .25, .1], [-.11, -.09, .57]])
    x = m.add_exchange(s[spins[0]], s[spins[3]], [1, 0], j.tolist())
    m.add_exchange(s[spins[0]], s[spins[3]], [0, 1], (mirror @ j @ mirror.T).tolist())

    def run(symmetry):
        c = glc.nlce(m, order=2, betas=[0, .32], symmetry=symmetry)
        c.add_static_structure_factor({"u": glc.spin("y", weights=[0, 1, 0, -.31]),
                                       "b": glc.bond_energy([x])})
        return c.run()

    r = run(dict(action="spin_space", antiunitary=anti))
    assert r["plan"]["factored_operators"]
    assert r["plan"]["orders"][-1]["solves"] == 1
    assert r["plan"].get("antiunitary_operations", 0) == int(anti)
    same_increments(r, run(False))


@spin_symmetry
def test_spin_space_local_onsite_axes():
    # Two spin-one sites with a common physical field. Only the onsite
    # multipoles determine the remaining rotation around that field.
    np = pytest.importorskip("numpy")
    m = glc.model(field=[0, 0, .81])
    h = np.array([[.2, .04j, .2+.1j], [-.04j, .1, -.04j], [.2-.1j, .04j, .2]])
    frames = []
    sites = []
    for i, phi in enumerate([.23, -.47]):
        c, s = math.cos(phi), math.sin(phi)
        frames.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
        u = np.diag(np.exp(1j*(phi-i*math.pi)*np.array([1, 0, -1])))
        sites.append(m.add_spin(1, [i/2], onsite=(u @ h @ u.conj().T).tolist()))
    for i in (0, 1):
        m.add_exchange(sites[i], sites[1-i], [i], (.31*frames[i].T @ frames[1-i]).tolist())

    def run(symmetry):
        c = glc.nlce(m, order=3, betas=[.53], symmetry=symmetry)
        c.add_observable("x", glc.spin("x", weights=[1, -.42]))
        c.add_covariances()
        return c.run()

    r = run(dict(action="spin_space", frames=[f.tolist() for f in frames]))
    assert r["plan"]["orders"][0]["solves"] == 1
    same_increments(r, run(False))


@spin_symmetry
@pytest.mark.skipif(not glc.has_xdiag, reason="optional XDiag")
@pytest.mark.parametrize("anti", [False, True])
def test_spin_space_iterative(anti):
    m, _ = _tilted_square(anti)
    def run(symmetry, solver):
        c = glc.nlce(m, order=5, ground_state=True, solver=solver, symmetry=symmetry,
                     limits=dict(nlce_measurement_basis=bool(symmetry)))
        c.add_expectation("x", glc.spin([.2, .3, .4]))
        c.add_static_structure_factor({s: glc.spin(s) for s in "xyz"})
        return c.run()

    r = run(dict(action="spin_space", antiunitary=anti), "xdiag")
    row = r.plan.orders[-1]
    assert row["xdiag_solves"] > 0 and row["measurement_rank"] < row["measurement_inputs"]
    same_increments(r, run(False, "ed"))


@spin_symmetry
@pytest.mark.parametrize("solver", ["eigen", "mkl"])
@pytest.mark.parametrize("action", ["axial", "spin_space"])
def test_antiunitary_ordered_trace(action, solver):
    if solver == "mkl" and not glc.has_nlce_mkl:
        pytest.skip("optional oneMKL")
    np = pytest.importorskip("numpy")
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[.26, .26, 1.3])
    a = m.add_spin(.5, [0, 0])
    j = np.array([[.52, .11, .07], [-.11, .12, .06], [.037, -.06, .24]])
    mirror = np.eye(3)[[1, 0, 2]]
    m.add_exchange(a, a, [1, 0], j.tolist())
    m.add_exchange(a, a, [0, 1], (mirror @ j @ mirror.T).tolist())
    def run(symmetry, dense):
        c = glc.nlce(m, order=4, betas=[.72], arithmetic="double", dense_solver=dense,
                     symmetry=symmetry)
        c.add_time_correlations({"x": glc.spin("x"), "z": glc.spin("z")},
                                pairs=[("x", "z"), ("z", "x")], times=[.71, -.17, .23])
        return c.run()
    r = run(dict(action=action, antiunitary=True), solver)
    assert r["plan"]["antiunitary_operations"] == 1
    assert bool(r.plan.orders[-1]["mkl_blocks"]) == (solver == "mkl")
    same_increments(r, run(False, "eigen"))


@spin_symmetry
@pytest.mark.parametrize("anti", [True, False])
@pytest.mark.parametrize("mode", ["ground", "thermal", "time", "density"])
def test_measurement_span_dispatch_and_antiunitary(anti, mode):
    m, x = _tilted_square(anti)
    xyz = {k: glc.spin(k) for k in "xyz"}
    # Include a complex raising operator and an oriented bond. Reversing a
    # time pair cannot be implemented by just transposing a real tensor.
    probes = dict(xyz, p=glc.onsite([[[0, 1], [0, 0]]]),
                  b=glc.bond_operator(x, [[0, .31, -.4], [-.1, 0, .23], [.25, -.71, 0]]))

    def run(threads, **limits):
        opts = dict(ground_state=True) if mode == "ground" else dict(
            betas=[.71] if mode == "time" else [0., .41])
        c = glc.nlce(m, order=5, solver="ed", symmetry=dict(action="spin_space", antiunitary=anti),
                     limits=limits, **opts)
        c.add_static_structure_factor(probes)
        if mode == "time":
            c.add_time_correlations(probes, times=[.1, -.37, 0., .21],
                                    pairs=[("p", "b"), ("z", "p"), ("x", "y")])
        elif mode != "density":
            c.add_expectation(dict(xyz, t=glc.spin([.75, -.25, .5])))
            c.add_susceptibility("x", "t")
            c.add_susceptibility("t")
        return c.run(threads=threads)

    direct = run(1, nlce_measurement_basis=False, nlce_sector_streaming=False)
    assert not any(q.get("measurement_basis_solves") for q in direct.plan.orders)
    for result in (run(1), run(2 if glc.has_openmp else 1, nlce_measurement_basis=True)):
        top = result.plan.orders[-1]
        assert top["measurement_rank"] < top["measurement_inputs"]
        assert bool(top.get("density_solves")) == (mode == "density")
        assert top["subtractions"] == direct.plan.orders[-1]["subtractions"]
        same_increments(result, direct)


def test_measurement_span_safety_and_explicit_controls():
    def run(delta, **limits):
        m = glc.model(field=[.1, .21, .3])
        a = m.add_spin(.5)
        m.add_exchange(a, a, [1], .31)
        c = glc.nlce(m, order=4, betas=[0., .65], limits=limits)
        c.add_static_structure_factor(dict(x=glc.spin("x"), y=glc.spin("y"),
                                           u=glc.spin([1., 1., delta])))
        return c.run(threads=1)
    ref = run(0., nlce_measurement_basis=False, nlce_sector_streaming=False)
    r = run(0.)
    assert r.plan.orders[-1]["measurement_rank"] == 8
    same_increments(ref, r)
    # Near dependence with an additional nonzero component must never
    # remove that component, even if its norm is below the roundoff guard.
    for eps in [1e-10, 1e-19]:
        q = run(eps, nlce_measurement_basis=True)
        assert not q.plan.orders[-1].get("measurement_basis_solves")
        same_increments(q, run(eps, nlce_measurement_basis=False))
    with pytest.raises(ValueError, match="nlce_measurement_basis"):
        run(0., nlce_measurement_basis=1)
