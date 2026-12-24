"""Synthetic poles with independently known residues and clean or ambiguous answers."""
import json
import math
import os
from pathlib import Path
import subprocess

import pytest

import glc


def two_poles(a, b, ra, rb, order=8):
    """Maclaurin series of ra/(x-a) + rb/(x-b)."""
    return glc.Series([-ra/a**(n+1) - rb/b**(n+1) for n in range(order+1)])


def test_cancellation_is_local_and_does_not_change_raw_data():
    s = two_poles(0.125, 0.625, 1.4e-7, -0.6)
    fit = s.pade(3, 2)
    original = (fit.poles, fit.zeros, fit.numerator, fit.denominator)
    poles = fit.pole_diagnostics()
    assert [p.position for p in poles] == fit.poles
    rejected, kept = sorted(poles, key=lambda p: p.position.real)
    assert rejected.defective
    assert rejected.reasons == ["near_cancellation"]
    assert rejected.residue == pytest.approx(1.4e-7, abs=1e-12)
    assert rejected.nearest_zero in fit.zeros
    assert rejected.zero_distance == pytest.approx(abs(rejected.position-rejected.nearest_zero))
    assert rejected.relative_separation < 1e-6
    assert rejected.nearest_pole_distance == pytest.approx(0.5)
    assert kept.condition > 0 and not kept.defective
    choice = fit.select_pole(positive=True)
    assert choice.status == "selected" and len(choice.rejected) == 1
    assert choice.position == pytest.approx(0.625)
    assert choice.residue == pytest.approx(-0.6)
    for override in [dict(exclude_defective=False), dict(cancellation_tolerance=1e-9)]:
        assert fit.select_pole(**override).status == "ambiguous"
    assert original == (fit.poles, fit.zeros, fit.numerator, fit.denominator)


def test_residue_sign_is_opt_in_and_warnings_are_advisory():
    fit = two_poles(0.375, 0.625, 0.0014, -0.58).pade(3, 2)
    choice = fit.select_pole(positive=True, residue_tolerance=0.01)
    assert choice.status == "ambiguous"
    assert choice.position is None and choice.residue is None
    assert len(choice.candidates) == 2 and not choice.rejected
    weak = min(choice.candidates, key=lambda p: abs(p.residue))
    assert "small_residue" in weak.flags and not weak.defective
    signed = fit.select_pole(positive=True, residue_sign=-1)
    assert signed.position == pytest.approx(0.625)
    assert signed.rejected[0].reasons == ["residue_sign"]
    assert fit.select_pole(residue_sign=1).position == pytest.approx(0.375)
    assert fit.select_pole(interval=(0, 0.5)).position == pytest.approx(0.375)
    assert fit.select_pole(interval=(1, 2)).status == "no_candidate"
    assert fit.select_pole(interval=(0, 0.5), residue_sign=-1).status == "no_candidate"


def test_scales_and_missing_zeros():
    s = two_poles(0.125, 0.625, 1.4e-7, -0.6)
    reference = s.pade(3, 2).pole_diagnostics()
    for x_unit, f_unit in [(8, 1000), (0.5, 0.125)]:
        rescaled = glc.pade([c * f_unit / x_unit**k for k, c in enumerate(s.coefficients)], 3, 2)
        for p in reference:
            q = min(rescaled.pole_diagnostics(), key=lambda t: abs(t.position-p.position*x_unit))
            assert q.defective == p.defective
            assert q.condition == pytest.approx(p.condition)
            assert q.relative_separation == pytest.approx(p.relative_separation)
            assert q.scaled_residue == pytest.approx(p.scaled_residue)
    fit = glc.pade([2, 1], 0, 1)
    p, = fit.pole_diagnostics()
    assert p.nearest_zero is p.zero_distance is p.relative_separation is None
    assert p.nearest_pole_distance is None and p.scaled_residue == 1
    assert fit.pole_diagnostics(x_scale=4, f_scale=10)[0].scaled_residue == pytest.approx(0.1)
    assert fit.select_pole(interval=(2, 2)).status == "selected"
    assert glc.pade([1, -1], 0, 1).select_pole(positive=True).status == "no_candidate"


def test_conjugate_pair_and_multiple_root():
    fit = glc.dlog_pade([1, 1, 1.5, 1.5, 7/8, 19/40], 2, 2)
    assert fit.select_pole().status == "ambiguous"
    for p in fit.pole_diagnostics():
        assert p.position == pytest.approx(1j if p.position.imag > 0 else -1j)
        assert p.residue == pytest.approx(1 + p.position/2)
        assert p.residue == pytest.approx(glc.pade_residue(fit, p.position))
    for kwargs in [dict(positive=True), dict(residue_sign=1), dict(interval=(-2, 2))]:
        result = fit.select_pole(**kwargs)
        assert result.status == "no_candidate"
        assert all(p.reasons == ["nonreal"] for p in result.rejected)
    double = glc.pade([1, 2, 3], 0, 2)
    result = double.select_pole(exclude_defective=False)
    assert len(result.rejected) == 2 and result.status == "no_candidate"
    assert all(p.defective and p.residue is None and "unresolved" in p.reasons
               for p in result.rejected)
    assert glc.pade([1, 2], 1, 0).select_pole().status == "no_candidate"


def test_dlog_order_tracks_origin_power_and_rank_failures():
    s = glc.Series([0, 0] + [1] * 10)  # x^2 / (1-x)
    a = s.pade_analysis(dlog=True, max_degree=4, positive=True, residue_sign=-1)
    assert a.consensus.status == "stable" and a.consensus.position == pytest.approx(1)
    assert a.consensus.residue == pytest.approx(-1)
    assert all(p.order == p.m + p.n + 3 and p.position != 0 for p in a.poles)
    assert all(row.fit.origin_power == 2 for row in a.approximants if row.fit)
    assert any(r.status == "rejected" and r.reason and r.fit is None for r in a.approximants)
    assert sum(o.fits for o in a.consensus.by_order) == a.consensus.fits
    assert "Consensus stable" in str(a) and "[1/1]" in str(a)
    assert glc.pade_residue(s.dlog_pade(1, 1), 0) == 2
    assert glc.pade_analysis([1], dlog=True).consensus.status == "no_candidate"
    with pytest.raises(ValueError, match="zero series"):
        glc.pade_analysis([0, 0], dlog=True)


def test_separate_branches_and_order_support():
    s = two_poles(0.5, 1, -1, 1)
    a = s.pade_analysis(min_order=4, max_degree=4, positive=True)
    assert a.consensus.status == "ambiguous"
    assert a.consensus.position is a.consensus.residue is None
    assert sorted(b.position.real for b in a.branches if b.stable) == pytest.approx([0.5, 1])
    for b in a.branches:
        assert len(b.members) == len({(p.m, p.n) for p in b.members})
    c = glc.pade_analysis(s, min_order=4, max_degree=4, residue_sign=-1).consensus
    assert c.status == "stable" and c.position == pytest.approx(0.5)
    assert c.spread < 1e-10 and c.residue_spread < 1e-10
    assert [row.order for row in c.by_order] == [4, 5, 6]
    assert all(row.residue == pytest.approx(-1) for row in c.by_order)
    only_one_order = s.pade_analysis(min_order=6, max_degree=4, min_fits=1)
    assert only_one_order.consensus.status == "insufficient"
    assert s.pade_analysis(min_order=9).consensus.status == "no_candidate"
    # A large degree cap cannot turn a single [0/1] into multiple fits.
    assert glc.pade_analysis([1, 1], min_orders=1).consensus.status == "insufficient"
    # Conversely, extending an input beyond the degree cap adds no votes.
    for length in [9, 40]:
        a = glc.pade_analysis([1]*length, max_degree=4)
        assert [(r.order, r.fits) for r in a.consensus.by_order] == [(1, 1), (2, 2), (3, 1), (4, 1)]


def test_competing_close_poles_cannot_vote_twice_and_old_fit_cannot_win():
    # Both candidates of a single fit lie well within one matching radius.
    a = two_poles(0.5, 0.51, -1, -1, 4).pade_analysis(
        min_order=4, max_degree=2, min_orders=1, min_fits=2)
    assert len(a.branches) == 2 and all(len(b.members) == 1 for b in a.branches)
    assert a.consensus.status == "insufficient"
    # The first two orders contain a positive pole. At order 3 it moves away.
    a = glc.pade_analysis([1, 1, 1, -3], interval=(0.99, 1.01), min_fits=2)
    assert any(len(b.members) >= 2 for b in a.branches)
    assert a.consensus.status == "insufficient"


def test_order_summary_measures_position_and_residue_separately():
    s = glc.Series([1, 1, 1.01])
    a = s.pade_analysis(max_degree=1, min_fits=2)
    c = a.consensus
    assert c.status == "stable" and c.fits == 2
    assert c.position == pytest.approx((1 + 1/1.01)/2)
    assert c.spread == pytest.approx(1 - 1/1.01)
    assert c.residue_spread == pytest.approx(1 - 1/1.01**2)
    assert s.pade_analysis(max_degree=1, min_fits=2, match_tolerance=0.001).consensus.status == "insufficient"


@pytest.mark.parametrize("opts", [
    dict(residue_sign=-2), dict(residue_sign=1.5), dict(residue_sign=True),
    dict(interval=(1, 0)), dict(interval=(0, math.inf)), dict(interval=[0]),
    dict(x_scale=0), dict(f_scale=-1), dict(positive="false"),
    dict(real_tolerance=1), dict(cancellation_tolerance=-0.1), dict(residue_tolerance=math.nan),
    dict(exclude_defective=0), dict(positve=True),
])
def test_invalid_options_fail_explicitly(opts):
    s = glc.Series([1, 1])
    for call in [s.pade_analysis, s.pade(0, 1).select_pole, s.pade(0, 1).pole_diagnostics]:
        with pytest.raises((ValueError, TypeError)):
            call(**opts)


@pytest.mark.parametrize("opts", [
    dict(max_degree=0), dict(min_order=-1), dict(min_orders=0), dict(min_fits=0),
    dict(match_tolerance=-1), dict(match_tolerance=math.inf), dict(dlog="yes"),
])
def test_invalid_analysis_options(opts):
    with pytest.raises((ValueError, TypeError)):
        glc.pade_analysis([1, 1], **opts)


def test_cli_and_python_agree(tmp_path):
    binary = Path(os.environ.get("GLC_TEST_BINARY", "build/python-interface/glc"))
    if not binary.is_file() and "GLC_TEST_BINARY" not in os.environ:
        pytest.skip("set GLC_TEST_BINARY to test the CLI")
    data = tmp_path / "s.json"
    coefficients = [0, 0] + [1]*8
    data.write_text(json.dumps({"series": {"s": {"coefficients": coefficients}}}))

    def run(command, *args, ok=True):
        p = subprocess.run([binary, command, data, *args, "--series", "s", "--dlog"],
                           text=True, capture_output=True)
        if ok:
            assert p.returncode == 0, p.stderr
            return json.loads(p.stdout)
        assert p.returncode and p.stderr

    raw = run("pade", "1", "1")
    assert "selection" not in raw and "pole_diagnostics" not in raw
    options = ["--positive", "--interval", "0.9", "1.1", "--residue-sign", "-1"]
    fit = run("pade", "1", "1", "--diagnostics", *options)
    assert {k: fit[k] for k in raw} == raw
    assert fit["selection"]["status"] == "selected"
    assert fit["pole_diagnostics"][0]["residue"] == [-1, 0]
    assert fit["pole_diagnostics"][0]["nearest_zero"] is None
    table = run("pade-analysis", "--max-degree", "3", "--min-order", "4", *options)
    a = glc.pade_analysis(coefficients, max_degree=3, min_order=4, dlog=True,
                          positive=True, residue_sign=-1, interval=(0.9, 1.1))
    assert table["consensus"]["status"] == a.consensus.status == "stable"
    assert table["consensus"]["fits"] == a.consensus.fits
    assert complex(*table["consensus"]["position"]) == a.consensus.position
    assert [row["status"] for row in table["approximants"]] == [r.status for r in a.approximants]
    assert [complex(*p["position"]) for p in table["poles"]] == [p.position for p in a.poles]
    assert table["branches"][0]["by_order"] == table["consensus"]["by_order"]
    assert run("pade-analysis", "--residue-sign", "1")["consensus"]["position"] is None
    run("pade-analysis", "--residue-sign", "-1.5", ok=False)
    run("pade-analysis", "--interval", "1", "0", ok=False)


def unit_example():
    """Series of (1-x)^(-1.3) (1+x/1.7)^0.6 (1+x²/3)^0.4."""
    def binomial(a, u, step=1):
        c = [0.] * 13
        term = 1.
        for k in range(12 // step + 1):
            c[k * step] = term
            term *= (a - k) / (k + 1) * u
        return c

    def times(a, b):
        return [sum(a[i] * b[n-i] for i in range(n+1)) for n in range(13)]

    return times(times(binomial(-1.3, -1), binomial(.6, 1/1.7)), binomial(.4, 1/3, 2))


UNITS = [.003, .01, .05, .1, .5, 1., 3., 30., 100., 300.]


@pytest.mark.parametrize("j", UNITS)
def test_pade_table_and_pole_votes_independent_of_units(j):
    base = unit_example()
    scaled = [c*j**n for n, c in enumerate(base)]

    def eligible(c, at):
        rows = glc.pade_table(c, at=at, max_degree=6)["approximants"]
        return {(r["m"], r["n"]): r for r in rows if r.get("eligible")}

    expected = eligible(base, .8)
    fits = eligible(scaled, .8/j)
    assert (6, 6) in expected and fits.keys() == expected.keys()
    for key, ref in expected.items():
        assert fits[key]["value"] == pytest.approx(ref["value"], rel=1e-7, abs=0)
        assert fits[key]["reciprocal_condition"] == pytest.approx(
            ref["reciprocal_condition"], rel=1e-7, abs=0)

    a = glc.pade_analysis(base, positive=True)
    b = glc.pade_analysis(scaled, positive=True)
    assert [(r.m, r.n, r.status) for r in a.approximants] == [
        (r.m, r.n, r.status) for r in b.approximants]
    assert b.consensus.status == a.consensus.status == "stable"
    assert b.consensus.by_order[-1].order == 12
    assert [(r.order, r.fits) for r in b.consensus.by_order] == [
        (r.order, r.fits) for r in a.consensus.by_order]
    assert b.consensus.position*j == pytest.approx(a.consensus.position, rel=1e-8)
    assert b.consensus.residue*j == pytest.approx(a.consensus.residue, rel=1e-8)


@pytest.mark.parametrize("j", UNITS)
@pytest.mark.parametrize("order", [11, 12])
def test_integrated_differential_approximants_in_input_units(j, order):
    base = unit_example()[:order+1]
    scaled = [v*j**k for k, v in enumerate(base)]

    def table(c, at):
        rows = glc.ida_table(c, at=at, max_degree=4)["approximants"]
        return {(r["p_degree"], r["q_degree"], r["r_degree"]): r for r in rows}

    reference = table(base, .8)
    fits = table(scaled, .8/j)
    assert fits.keys() == reference.keys()
    assert fits[order-8, 3, 3]["status"] == "accepted"
    for key, ref in reference.items():
        row = fits[key]
        assert row["status"] == ref["status"]
        assert row["reciprocal_condition"] == pytest.approx(
            ref["reciprocal_condition"], rel=1e-7, abs=0)
        assert row["value"] == pytest.approx(ref["value"], rel=1e-7)
        for name in ("p", "q", "r"):
            restored = [v/j**(k+(name != "p")) for k, v in enumerate(row[name])]
            assert restored == pytest.approx(ref[name], rel=1e-7, abs=1e-8)
        assert len(row["singularities"]) == len(ref["singularities"])
        for pos in ref["singularities"]:
            assert min(abs(complex(*z)*j-complex(*pos)) for z in row["singularities"]) < 1e-6


@pytest.mark.parametrize("j", UNITS)
def test_redundant_denominators_still_rejected(j):
    for step in (1, 2):
        coeff = [j**k if k % step == 0 else 0 for k in range(7)]
        table = glc.pade_table(coeff, at=.5/j, max_degree=3)
        row, = [r for r in table["approximants"] if r["m"] == r["n"] == 3]
        assert row["status"] == "rejected" and "defective" in row["reason"]
        with pytest.raises(RuntimeError, match="defective"):
            glc.pade(coeff, 3, 3)


def small_first(first, j):
    """first + tanh(x) + x²/(1+x) through order ten, with x = j*beta."""
    tanh = [0, 1, 0, -1/3, 0, 2/15, 0, -17/315, 0, 62/2835, 0]
    rest = [0, 0] + [(-1)**k for k in range(9)]
    return [first] + [(tanh[k]+rest[k])*j**k for k in range(1, 11)]


@pytest.mark.parametrize("j", [.01, 1., 100.])
@pytest.mark.parametrize("first", [1., 1e-2, 1e-3, 1e-6, 2e-17, 1e-300, 0.])
def test_small_first_coefficient_keeps_high_order_fits(first, j):
    x = .6
    exact = first + math.tanh(x) + x*x/(1+x)
    c = small_first(first, j)
    rows = [r for r in glc.pade_table(c, at=x/j, max_degree=5)["approximants"]
            if r["m"] + r["n"] >= 9]
    assert len(rows) == 3 and all(r.get("eligible") for r in rows)
    assert min(abs(r["value"] - exact) for r in rows) < 1e-6
    assert glc.pade(c, 5, 5).numerator[0] == pytest.approx(first, abs=0, rel=1e-14)
    rows = glc.ida_table(c, at=x/j, max_degree=4)["approximants"]
    assert len(rows) == 6 and all(r["status"] == "accepted" for r in rows)
    assert min(abs(r["value"] - exact) for r in rows) < 1e-5


@pytest.mark.parametrize("j", [.01, 1., 100.])
def test_small_last_coefficient_and_scalar_denominator(j):
    c = [v*j**k for k, v in enumerate([0., .25, -.125, 1e-20])]
    fit = glc.pade(c, 1, 2)
    assert fit.evaluate(.5/j) == pytest.approx(.125/1.3125, rel=1e-9)
    # The next series favors a different solve scale. The near-cancellation
    # distance must still be measured in the original first-edge units.
    c = [v*j**k for k, v in enumerate([-.01, 1, 1.4, .14, .1, -1.6])]
    assert glc.pade(c, 3, 2).near_cancellations == 0
    # Every scalar system has condition one. A scale set by the tiny
    # constant alone would hide the linear term of the denominator.
    c = [2e-17, j, j*j]
    assert glc.pade(c, 1, 1).poles == pytest.approx([1/j])
    row, = [r for r in glc.pade_table(c, at=1.2/j)["approximants"] if r["m"] == 1]
    assert row["pole_between_origin_and_evaluation"] and not row["eligible"]


@pytest.mark.parametrize("j", [.01, 1., 100.])
def test_extra_hull_scales_do_not_rescue_redundant_pade(j):
    # The tail is exactly geometric before rounding in the input units.
    base = [-6/7, 1.5] + [-127/56*(-.75)**i for i in range(4)]
    c = [v*j**k for k, v in enumerate(base)]
    assert glc.pade(c, 2, 1).denominator[1] == pytest.approx(.75*j)
    with pytest.raises(RuntimeError, match="defective"):
        glc.pade(c, 3, 2)


@pytest.mark.parametrize("j", [1e-12, .01, 1., 100., 1e12])
def test_dlog_unresolved_leading_term(j):
    c = small_first(2e-17, j)
    for call in (lambda: glc.dlog_pade(c, 2, 2), lambda: glc.pade_table(c, dlog=True),
                 lambda: glc.pade_analysis(c, dlog=True)):
        with pytest.raises(ValueError, match="leading coefficient at order 0.*roundoff"):
            call()
    assert c[0] == 2e-17
    c[0] = 0.
    assert glc.dlog_pade(c, 1, 1).origin_power == 1
    # Overall amplitude and changes of units alone cannot trigger the check.
    small = [1e-24*j**k for k in range(5)]
    assert glc.dlog_pade(small, 0, 1).evaluate(.5/j)/j == pytest.approx(2.)


def test_cli_dlog_leading_term(tmp_path):
    binary = Path(os.environ.get("GLC_TEST_BINARY", "build/python-interface/glc"))
    if not binary.is_file() and "GLC_TEST_BINARY" not in os.environ:
        pytest.skip("set GLC_TEST_BINARY to test the CLI")
    data = tmp_path / "leading.json"
    data.write_text(json.dumps(small_first(2e-17, .01)))
    for args in (["pade", data, "2", "2"], ["pade-analysis", data], ["pade-table", data]):
        p = subprocess.run([binary, *args, "--dlog"], text=True, capture_output=True)
        assert p.returncode and "leading coefficient at order 0" in p.stderr and "roundoff" in p.stderr


def test_zero_and_single_term_series():
    fit = glc.pade([0., 0., -3., 0., 0.], 2, 2)
    assert fit.numerator == [0., 0., -3.] and fit.denominator == [1., 0., 0.]
    assert glc.pade([0.]*4, 3, 0).evaluate(2) == 0
    with pytest.raises(RuntimeError, match="defective"):
        glc.pade([0.]*7, 3, 3)
    with pytest.raises(RuntimeError, match="defective"):
        glc.differential_approximant([0.]*7, 2, 1, 1)


@pytest.mark.parametrize("j", [1e-12, .01, 1., 100., 1e12])
def test_nonzero_leading_power_and_unused_tail(j):
    # F(x) = a (exp(jx) - 1 - jx), so F' - jF = a j² x.
    a = -2.5
    c = [0, 0, a*j**2/2, a*j**3/6]
    for coeffs in (c, c+[1.e250]):
        d = glc.differential_approximant(coeffs, 0, 0, 1)
        assert d.initial == 0 and d.p == [1.]
        assert d.q[0]/j == pytest.approx(-1.)
        assert d.r[0] == 0 and d.r[1]/j**2 == pytest.approx(a)
        assert d.evaluate(.8/j) == pytest.approx(a*(math.exp(.8)-1.8), rel=1e-9)
        p = glc.pade(coeffs, 2, 1)
        assert p.numerator[2]/j**2 == pytest.approx(a/2)
        assert p.denominator[1]/j == pytest.approx(-1/3)
        assert p.poles[0]*j == pytest.approx(3.)
        assert p.evaluate(.8/j) == pytest.approx(a*.8**2/(2*(1-.8/3)))

    # The origin factor is separate from the rational logarithmic derivative.
    f = glc.dlog_pade([0, 0, a, a*j, a*j**2, 1.e250], 0, 1)
    assert f.origin_power == 2 and f.poles[0]*j == pytest.approx(1.)
    assert f.evaluate(.25/j)/j == pytest.approx(8+4/3)
    with pytest.raises(RuntimeError, match="origin"):
        f.evaluate(0)


@pytest.mark.parametrize("j", [1e-12, 1., 1e12])
def test_intervening_poles_complex_pairs_and_cancellations(j):
    def row(c, m, n):
        table = glc.pade_table([x*j**k for k, x in enumerate(c)], at=.8/j)
        return next(r for r in table["approximants"] if (r["m"], r["n"]) == (m, n))

    # Poles at (1 ± i)/(2j) project into the path but lie well off it.
    assert row([1, 2, 2], 0, 2)["eligible"]
    real = row([1, 2], 0, 1)
    assert real["pole_between_origin_and_evaluation"] and not real["eligible"]
    assert row([1, .5, .5], 1, 1)["eligible"]  # Pole and zero a factor of two apart.
    near = row([1, 1e-8, 1e-8], 1, 1)
    assert near["near_pole_zero_cancellations"] == 1 and not near["eligible"]

    # (1-2x+2x²) y' = y has those same two complex singularities.
    d = glc.differential_approximant([x*j**k for k, x in enumerate(
        [1, 1, 3/2, 11/6, 41/24])], 2, 0, 0)
    assert d.evaluate(.8/j) == pytest.approx(math.exp(math.atan(.6)+math.pi/4), rel=1e-9)
    singular = glc.differential_approximant([1, 2*j, 4*j**2, 8*j**3], 1, 0, 0)
    with pytest.raises(RuntimeError, match="singularity"):
        singular.evaluate(.8/j)


def test_cli_tiny_complex_poles(tmp_path):
    binary = Path(os.environ.get("GLC_TEST_BINARY", "build/python-interface/glc"))
    if not binary.is_file() and "GLC_TEST_BINARY" not in os.environ:
        pytest.skip("set GLC_TEST_BINARY to test the CLI")
    data = tmp_path / "tiny.json"
    data.write_text(json.dumps([1., 2e12, 2e24]))
    table = json.loads(subprocess.check_output(
        [binary, "pade-table", data, "--at", "8e-13", "--max-degree", "2"]))
    row, = [r for r in table["approximants"] if (r["m"], r["n"]) == (0, 2)]
    assert not row["pole_between_origin_and_evaluation"]
    assert table["eligible_fits"] == glc.pade_table(
        [1., 2e12, 2e24], at=8e-13, max_degree=2)["eligible_fits"]
