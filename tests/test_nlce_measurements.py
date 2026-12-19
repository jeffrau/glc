"""Thermal NLCE controls for the mixed-observable paths and memory estimates."""
import itertools
import math

import pytest

import glc
from glc import experimental as ex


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
        c = ex.nlce(m, order=1, expansion=ex.cells(), betas=[0., .23, 1.1, 6., .23],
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
        c = ex.nlce(dimer(hx), expansion=ex.cells(), order=1, betas=[0, .3, 4],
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
        q = ex.nlce(m, order=2, symmetry=False, betas=[.3, 3], limits=limits)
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
        c = ex.nlce(m, expansion=ex.cells(), order=1, betas=[.1, .5, 2],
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
        c = ex.nlce(m, order=4, betas=[.17, 0., 1.2, 1.2, 80.], limits=limits)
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
        c = ex.nlce(m, order=5, betas=[0, .3, 9], limits=limits)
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
        c = ex.nlce(m, order=7, betas=[0., .2, 1.], limits=limits)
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
    c = ex.nlce(m, order=2, betas=[0., 1.], limits={"nlce_batch_columns": 1})
    bare = c.run()
    assert all(row["batch_columns"] == 0 for row in bare["plan"]["orders"])
    c.add_static_structure_factor({"x": glc.spin("x", site=a)})
    r = c.run()
    assert r.energy.values == bare.energy.values
    assert r.variance("x", per="cell").values[-1][0] == pytest.approx(.25)


@pytest.mark.parametrize("cap", [0, -1, .5, True, "4"])
def test_invalid_batch_limit(cap):
    with pytest.raises((ValueError, RuntimeError, TypeError), match="nlce_batch_columns"):
        ex.nlce(dimer(), order=1, betas=[0], limits={"nlce_batch_columns": cap}).run()


def test_ground_state_has_no_thermal_batches():
    with pytest.raises((ValueError, RuntimeError), match="thermal only"):
        ex.nlce(dimer(), order=1, ground_state=True, limits={"nlce_batch_columns": 1}).run()


def test_nonhermitian_cross_covariance_keeps_phase_and_orientation():
    # B = i A + 2 A†. On a diagonal site the off-diagonal means vanish.
    m = glc.model()
    a = m.add_local([[0, 0], [0, 1]], {"a": [[0, 1], [0, 0]], "b": [[0, 1j], [2, 0]]})
    c = ex.nlce(m, order=1, betas=[0., .3, 2.5], limits={"nlce_batch_columns": 1})
    c.add_static_structure_factor({name: glc.operator(a, name) for name in "ab"})
    r = c.run()
    for i, beta in enumerate(r.betas):
        p = 1/(1+math.exp(beta))
        assert r.covariance("a", "b", per="cell").values[0][i] == pytest.approx(1j*p, abs=2e-14)
        assert r.covariance("b", "a", per="cell").values[0][i] == pytest.approx(-1j*p, abs=2e-14)
