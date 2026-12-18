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
