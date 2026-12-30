"""High-temperature mutual information on connected supports and open boxes."""
from fractions import Fraction as F
import json
import math
import os
import subprocess

import pytest

import glc
import glc.experimental as ex

mi = ex.renyi_mutual_information
X, Y = ([1, 0], .5), ([0, 1], .5)
CUT = [([1], .5)]
EXACT = pytest.mark.skipif(not glc.has_exact, reason="requires GMP")
MODES = ["floating"] + (["quad"] if glc.has_quad else []) + (["rational"] if glc.has_exact else [])


def xyz(a, b, c):
    return [[a, 0, 0], [0, b, 0], [0, 0, c]]


def square(delta=4, *, field=None, reverse=False, cross=False):
    cell = glc.unit_cell([1, 0], [0, 1])
    a = cell.add_site([0, 0])
    m = glc.model(cell, spin=.5, field=field)
    first = xyz(1, 1, delta)
    if cross:
        first[1][0] = 1e-12
    m.add_exchange(a, a, [-1 if reverse else 1, 0], first)
    m.add_exchange(a, a, [0, 1], xyz(1, 1, delta))
    return m


def dimer(delta=(1,), pos=None, *, field=None):
    d = len(delta)
    cell = glc.unit_cell(*([int(i == j) for i in range(d)] for j in range(d)))
    m = glc.model(cell, field=field)
    a = m.add_spin(.5)
    b = m.add_spin(.5, pos if pos is not None else [0] * d)
    m.add_exchange(a, b, list(delta), xyz(0, 0, 4))
    return m


def ed_series(h, dims, q, order):
    """Independent ED with normalized Gibbs coefficients and literal density powers."""
    import numpy as np
    e, v = np.linalg.eigh(h)
    rho = [(v * ((-e)**k / math.factorial(k))) @ v.conj().T for k in range(order + 1)]
    z = [op.trace().real for op in rho]
    for k in range(order + 1):
        rho[k] = (rho[k] - sum(z[j] * rho[k-j] for j in range(1, k+1))) / z[0]

    def entropy(matrices):
        power = matrices
        for _ in range(q - 1):
            power = [sum(power[i] @ matrices[k-i] for i in range(k+1))
                     for k in range(order + 1)]
        t = np.array([p.trace().real for p in power])
        t /= t[0]
        t[0] = 0
        x = t
        log = t.copy()
        for k in range(2, order + 1):
            x = np.convolve(x, t)[:order+1]
            log += (-1)**(k+1)*x/k
        return log / (1-q)

    def reduced(axis):
        return [op.reshape(dims + dims).trace(axis1=axis, axis2=axis+2) for op in rho]

    return entropy(reduced(0)) + entropy(reduced(1)) - entropy(rho)


@pytest.mark.parametrize("seed", [5, 17, 31])
def test_mixed_spins_complex_fields_and_exchange_against_ed(seed):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, 3)) / 3
    exchange = rng.normal(size=(3, 3)) / 3
    d = rng.normal(size=(3, 3)) + 1j*rng.normal(size=(3, 3))
    d = (d + d.conj().T) / 9
    m = glc.model()
    left = m.add_spin(.5, [0], field=list(a))
    right = m.add_spin(1, [.7], field=list(b), onsite=d.tolist())
    m.add_exchange(left, right, [0], exchange.tolist())
    r = mi(glc.high_temperature(m, order=7), planes=CUT, indices=[2, 3, 5])
    assert r["algorithm"] == "clusters"

    def spin(s):
        weights = np.arange(s, -s-1, -1)
        plus = np.diag(np.sqrt(s*(s+1) - weights[1:]*(weights[1:]+1)), 1)
        return np.array([(plus + plus.T)/2, (plus - plus.T)/2j, np.diag(weights)])

    A, B = spin(.5), spin(1)
    h = np.kron(np.eye(2), d - sum(j*x for j, x in zip(b, B)))
    h -= np.kron(sum(j*x for j, x in zip(a, A)), np.eye(3))
    h += sum(exchange[i, j] * np.kron(A[i], B[j]) for i in range(3) for j in range(3))
    for q in r.indices:
        assert r.series(q).coefficients == pytest.approx(ed_series(h, (2, 3), q, 7),
                                                        abs=3e-12, rel=2e-12)


@pytest.mark.parametrize("arithmetic", MODES)
def test_connected_three_site_cell_with_fields(arithmetic):
    np = pytest.importorskip("numpy")
    m = glc.model(field=[1, 0, -1])
    a, b, c = (m.add_spin(.5, [x]) for x in (0, .2, .6))
    m.add_exchange(a, b, [0], xyz(1, 1, 2))
    m.add_exchange(b, c, [0], xyz(0, -1, 2))
    m.add_exchange(a, c, [0], xyz(1, 1, 1))
    r = mi(glc.high_temperature(m, order=6, arithmetic=arithmetic), planes=CUT,
           indices=[2, 3, 4])
    sx = np.array([[0, 1], [1, 0]])/2
    sy = np.array([[0, -1j], [1j, 0]])/2
    sz = np.diag([.5, -.5])
    I = np.eye(2)

    def kron(a, b, c):
        return np.kron(a, np.kron(b, c))

    h = sum(l*kron(s, s, I) + r*kron(I, s, s) + kron(s, I, s)
            for s, l, r in zip((sx, sy, sz), (1, 1, 2), (0, -1, 2)))
    f = sz-sx
    h += kron(f, I, I) + kron(I, f, I) + kron(I, I, f)
    for q in r.indices:
        assert tuple(map(float, r.series(q).coefficients)) == pytest.approx(
            ed_series(h, (4, 2), q, 6), abs=4e-12, rel=4e-12)


@pytest.mark.parametrize("arithmetic", MODES)
@pytest.mark.parametrize("planes", [[X], [X, Y], [([1, 1], .5), ([1, -1], .5)]])
def test_rectangles_vs_all_interaction_supports(arithmetic, planes):
    c = glc.high_temperature(square(reverse=True), order=4, arithmetic=arithmetic,
                             limits={"max_clusters": None})
    r = mi(c, planes=planes, indices=[4, 2, 3])
    s = mi(c, planes=planes, indices=r.indices, method="clusters",
           threads=2 if glc.has_openmp else 1)
    assert r["algorithm"] == "rectangles" and r["cluster_count"] == 5
    assert s["algorithm"] == "clusters" and s["cluster_count"] == 118
    for q in r.indices:
        assert r.series(q).coefficients == s.series(q).coefficients
    if planes == [X]:
        assert r.series().coefficients == (0, 0, F(9, 8), F(3, 8), F(1619, 256))
    if planes == [X, Y]:
        assert r.series().coefficients == (0, 0, 0, 0, -F(177, 64))


@EXACT
def test_long_series_exact_large_index_and_fixed_width_fallback():
    # A pair with H = sigma_z sigma_z has maximally mixed marginals.
    # I_q = (log cosh(q beta) - q log cosh(beta))/(q-1).
    c = glc.high_temperature(dimer([3]), order=10, arithmetic="rational")
    r = mi(c, planes=CUT, indices=[2, 3, 11, 101])
    assert r["fixed_width_power_clusters"] == 1
    for q in r.indices:
        base = [0, 0, F(1, 2), 0, -F(1, 12), 0, F(1, 45), 0,
                -F(17, 2520), 0, F(31, 14175)]
        assert r.series(q).coefficients == tuple(
            F(3*(q**k-q), q-1)*v for k, v in enumerate(base))
    big = 10**22 + 7
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5)
    m.add_exchange(a, b, [1], xyz(0, 0, 4*big))
    s = mi(glc.high_temperature(m, order=6, arithmetic="rational"), planes=CUT)
    assert s["fixed_width_power_clusters"] == 0
    assert s.series().coefficients == tuple(x * big**k/3
                                           for k, x in enumerate(r.series().coefficients[:7]))


@EXACT
def test_component_contraction_and_integer_backends():
    m = square(F(5, 3))
    results = [mi(glc.high_temperature(m, order=6, arithmetic="rational", limits=limits),
                  planes=[X, Y], indices=[2, 3])
               for limits in ({}, {"sector_blocks": False}, {"exact_kernel": "gmp"})]
    a, b, g = results
    assert a["largest_thermal_block"] < b["largest_thermal_block"]
    assert g["fixed_width_power_clusters"] == 0 < a["fixed_width_power_clusters"]
    for q in a.indices:
        assert a.series(q).coefficients == b.series(q).coefficients == g.series(q).coefficients


@pytest.mark.parametrize("arithmetic", MODES)
def test_offsets_orthants_and_sublattice_index(arithmetic):
    def leading(model, cuts):
        return mi(glc.high_temperature(model, order=2, arithmetic=arithmetic),
                  planes=cuts).series().coefficients[2]

    m = dimer([0], [.3])
    assert leading(m, [([1], .3)]) == 1
    assert leading(m, [([1], .4)]) == 0
    tilted = [([1, 1], .5), ([1, -1], .5)]
    # Both projections of a translation must have equal parity.
    assert leading(dimer([2, 0]), tilted) == -1
    assert leading(dimer([1, 0]), tilted) == -.5
    assert leading(dimer([1, 0]), [tilted[0], ([1, -1], 1.5)]) == 0
    assert leading(dimer([1, 1, 1]), [([1, 0, 0], .5), ([0, 1, 0], .5),
                                      ([0, 0, 1], .5)]) == .25


@pytest.mark.parametrize("arithmetic", MODES)
def test_saved_result_input_cli_and_readers(tmp_path, arithmetic):
    c = glc.high_temperature(square(), order=5, arithmetic=arithmetic)
    original = c.request()
    r = mi(c, planes=[X], indices=[3, 2])
    assert c.request() == original and r.arithmetic == arithmetic
    assert r.series().variable == "beta" and r.order == 5
    path = tmp_path / "result.json"
    r.save(path)
    s = ex.ThermalRenyiResult.load(path)
    assert s.indices == (3, 2) and s.series(3).coefficients == r.series(3).coefficients
    assert glc.Result.load(path).series(3).coefficients == r.series(3).coefficients
    with pytest.raises(ValueError, match="ThermalRenyiResult"):
        glc.Result(dict(r))
    with pytest.raises(ValueError, match="not requested"):
        s.series(4)
    broken = json.loads(path.read_text())
    broken["renyi_mutual_information"]["coefficients"]["3"].pop()
    with pytest.raises(ValueError):
        ex.ThermalRenyiResult(broken)
    path.write_text(json.dumps(r["input"]))
    assert glc.run(path).series().coefficients == r.series().coefficients
    if os.environ.get("GLC_TEST_BINARY"):
        out = subprocess.check_output([os.environ["GLC_TEST_BINARY"], "run", path, "--order", "4"])
        via_cli = ex.ThermalRenyiResult(json.loads(out))
        assert via_cli.order == 4
        assert via_cli.series().coefficients == r.series().coefficients[:5]


@pytest.mark.parametrize("arithmetic", MODES)
def test_no_interactions(arithmetic):
    for field in ([0, 0, 0], [1, 0, 2]):
        m = glc.model(field=field)
        m.add_spin(.5)
        r = mi(glc.high_temperature(m, order=6, arithmetic=arithmetic), planes=CUT)
        assert r["cut_clusters"] == 0
        assert r.series().coefficients == (0,) * 7


def test_energy_origin_and_cluster_decomposition():
    def trimer(shift):
        m = glc.model(field=[.25, 0, -.5])
        a = m.add_spin(.5, [0], onsite=[[shift+1, 0], [0, shift-1]])
        b, c = m.add_spin(.5, [.2]), m.add_spin(.5, [.8])
        m.add_exchange(a, b, [0], xyz(1, 1, 1))
        m.add_exchange(b, c, [0], xyz(-1, 1, 2))
        return mi(glc.high_temperature(m, order=6), planes=CUT, indices=[2, 4])

    shifted, plain = trimer(2**45), trimer(0)
    for q in plain.indices:
        assert shifted.series(q).coefficients == plain.series(q).coefficients


@pytest.mark.parametrize("change", [{"field": [0, 0, 1]}, {"cross": True}])
def test_auto_requires_certificate(change):
    c = glc.high_temperature(square(**change), order=3)
    assert mi(c, planes=[X])["algorithm"] == "clusters"
    with pytest.raises(ValueError, match="rectangles require"):
        mi(c, planes=[X], method="rectangles")


def test_chain_and_second_neighbours():
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], xyz(2, -1, 3))
    c = glc.high_temperature(m, order=6)
    fast = mi(c, planes=CUT)
    assert fast["algorithm"] == "rectangles" and fast["cluster_count"] == 3
    assert fast.series().coefficients == pytest.approx(
        mi(c, planes=CUT, method="clusters").series().coefficients, rel=0, abs=1e-14)
    m.add_exchange(a, a, [2], xyz(2, 2, 2))
    general = mi(glc.high_temperature(m, order=3), planes=CUT)
    assert general["algorithm"] == "clusters"
    assert general.series().coefficients[2] == (4+1+9+2*12)/16


def test_plan_admission_and_larger_index_cost():
    c = glc.high_temperature(square(), order=6)
    r = mi(c, planes=[X], plan_only=True)
    s = mi(c, planes=[X], plan_only=True, indices=[2, 3])
    assert r.plan_only and r["fits_workspace"]
    assert s["peak_worker_workspace_estimate"] > r["peak_worker_workspace_estimate"]
    assert r["peak_worker_workspace_estimate"] == mi(c, planes=[X])["peak_worker_workspace_estimate"]
    with pytest.raises(ValueError, match="plan_only"):
        r.series()
    c = glc.high_temperature(square(), order=6, limits={
        "max_local_workspace_bytes": r["peak_worker_workspace_estimate"]-1})
    assert not mi(c, planes=[X], plan_only=True)["fits_workspace"]
    with pytest.raises((ValueError, RuntimeError), match="workspace"):
        mi(c, planes=[X])


@pytest.mark.parametrize("key", ["max_clusters", "max_states", "max_support_workspace_bytes",
                                  "max_local_workspace_bytes"])
def test_resource_limits(key):
    c = glc.high_temperature(square(), order=4, limits={key: 1})
    with pytest.raises((ValueError, RuntimeError), match="max_|workspace"):
        mi(c, planes=[X])


@pytest.mark.parametrize("indices", [[], [1], [2, 2], [2.5], [True], [-1], [2**32]])
def test_index_validation(indices):
    with pytest.raises(ValueError):
        mi(glc.high_temperature(square(), order=4), planes=[X], indices=indices)


@pytest.mark.parametrize("planes", [[], [X, X], [([0, 2], 0)], [([1], .5)], [([1, 2], math.nan)]])
def test_invalid_geometry(planes):
    with pytest.raises(ValueError):
        mi(glc.high_temperature(square(), order=4), planes=planes)


def test_incompatible_requests():
    with pytest.raises(TypeError, match="high_temperature"):
        mi(glc.high_field(dimer(), order=2), planes=CUT)
    with pytest.raises(ValueError, match="ordinary quantum"):
        mi(glc.high_temperature(dimer(), order=3, backend="local"), planes=CUT)
    with pytest.raises(ValueError, match="translations"):
        mi(glc.high_temperature(dimer(), order=3, symmetry=True), planes=CUT)
    with pytest.raises(ValueError, match="at least two"):
        mi(glc.high_temperature(dimer(), order=1), planes=CUT)
    c = glc.high_temperature(dimer(), order=4)
    cfg = c.request()
    cfg.update(experimental="thermal_renyi_v1", renyi_mutual_information=dict(
        planes=[dict(normal=[1], offset=.5)], indices=[2], indx=3))
    with pytest.raises(ValueError, match="indx"):
        glc.run(cfg)
    c.add_expectation({"z": glc.spin("z")})
    with pytest.raises(ValueError, match="without other"):
        mi(c, planes=CUT)
