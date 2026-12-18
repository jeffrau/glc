"""Public quad arithmetic, independent controls, and lossless solver handoffs."""
import json
import os
import runpy
import subprocess
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from pathlib import Path

import pytest

import glc
import glc.experimental as exp

wide = pytest.mark.skipif(not glc.has_quad, reason="requires GLC_WITH_QUAD")
Z = [0, 0, 1]
X = [1, 0, 0]
XX = [[-4, 0, 0], [0, 0, 0], [0, 0, 0]]


def chain():
    m = glc.model(field=[0, 0, 2])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], XX)
    return m


def test_optional_target(tmp_path):
    assert type(glc.has_quad) is bool
    cfg = glc.high_field(chain(), order=2, arithmetic="quad").request()
    assert cfg["expansion"]["arithmetic"] == "quad"
    if not glc.has_quad:
        with pytest.raises(ValueError, match="GLC_WITH_QUAD"):
            glc.run(cfg)
        path = tmp_path / "model.json"
        path.write_text(json.dumps(glc.native_input(cfg)))
        with pytest.raises(ValueError, match="GLC_WITH_QUAD"):
            glc.run(path)
    # The explicit override always uses the standard solver.
    result = glc.run(cfg, arithmetic="floating")
    assert result.get("arithmetic", "floating") == "floating"
    assert result.energy.coefficients == pytest.approx([-1, 0, -.25])


@wide
def test_input_digits_and_real_signal(tmp_path):
    # Differences below long double resolution can be the observable itself.
    h = D("1.0000000000000000000000001")
    m = glc.model()
    m.add_spin(.5, field=[0, 0, h])
    m.add_spin(.5, field=[0, 0, 1])
    calc = glc.high_temperature(m, order=3, arithmetic="quad")
    calc.add_observable("diff", glc.spin(Z, weights=[1, -1]))
    r = calc.run()
    assert r["arithmetic"] == r["input"]["expansion"]["arithmetic"] == "quad"
    assert r["arithmetic_significand_bits"] == 113
    assert r["arithmetic_decimal_digits"] == 33
    assert abs(r.expectation("diff").coefficients[1] - 1.25e-26) < 1e-33
    assert r.to_decimal_dict()["input"]["model"]["sites"][0]["field"][2] == h
    path = tmp_path / "result.json"
    r.save(path)
    assert glc.Result.load(path).to_decimal_dict() == r.to_decimal_dict()
    assert r.to_dict()["arithmetic"] == "quad"


@wide
@pytest.mark.parametrize("backend", ["spin", "local"])
def test_small_terms_and_thermal_passes(backend):
    h = 2.**-100
    m = glc.model(field=[0, 0, h])
    m.add_spin(.5)
    c = glc.high_temperature(m, order=5, field_order=4, backend=backend, arithmetic="quad")
    c.add_observable("z", glc.spin(Z))
    r = c.run()
    assert r.expectation("z").coefficients[1] == h / 4
    assert r.field_derivative("z", 3).coefficients[4] == -h / 8
    assert r.variance("z").coefficients[0] == .25
    assert r["input"]["expansion"]["arithmetic"] == "quad"
    c.add_covariances(momenta=[[0]])
    saved = c.run()
    assert saved.variance("z").coefficients == r.variance("z").coefficients


@wide
@pytest.mark.parametrize("backend", ["spin", "local"])
def test_general_frequency_moments(backend):
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], -2)
    c = glc.frequency_moments(m, order=4, backend=backend, arithmetic="quad")
    c.add_observable("z", glc.spin([0, 0, 2]))
    r = c.run()
    assert r.frequency_correlation("z") == pytest.approx([1, 0, 4, 0, 44])


@wide
@pytest.mark.parametrize("n", [1, 2, 3])
def test_classical_reference(n):
    m = glc.model()
    a = m.add_spin(glc.classical_spin(n))
    m.add_exchange(a, a, [1], -1)
    def solve(mode):
        calc = glc.high_temperature(m, order=6, arithmetic=mode)
        calc.add_observable("m", glc.spin(Z if n == 1 else X))
        assert "kernel" in calc.describe()
        return calc.run()
    r = solve("quad")
    assert r.susceptibility("m").coefficients[1] == pytest.approx(1 / n)
    if glc.has_exact:
        exact = solve("rational")
        with localcontext() as ctx:
            ctx.prec = 55
            for x, f in zip(r.susceptibility("m").coefficients_decimal,
                            exact.susceptibility("m").coefficients, strict=True):
                assert abs(x - D(f.numerator) / D(f.denominator)) < D("1e-30")


@wide
def test_load_and_reuse_all_digits(tmp_path):
    m = glc.model(field=[0, 0, 2])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[F(1, 3), 0, 0], [0, F(1, 3), 0], [0, 0, 0]])
    calc = glc.high_field(m, order=3, arithmetic="quad")
    calc.add_excitations(momenta=[[0]])
    r = calc.run()
    assert r["arithmetic"] == "quad"
    with localcontext() as ctx:
        ctx.prec = 55
        target = D(1) / 3
        for result in [r, glc.Result(r.to_dict())]:
            assert abs(result.band_series([0]).coefficients_decimal[1] - target) < D("1e-32")
        p = tmp_path / "r.json"
        r.save(p)
        restored = glc.Result.load(p)
        assert r.to_decimal_dict() == restored.to_decimal_dict()
        assert abs(restored.band_series([0]).coefficients_decimal[1] - target) < D("1e-32")
        assert restored.band_branches([[.1]]) == r.band_branches([[.1]])
        if "GLC_TEST_BINARY" in os.environ:
            out = subprocess.check_output([os.environ["GLC_TEST_BINARY"], "spectrum",
                                           p, "--momenta", "[[0]]"])
            values = json.loads(out, parse_float=D)[0]["series"]["coefficients"]
            assert abs(values[1] - target) < D("1e-32")


@wide
def test_json_files_and_override(tmp_path):
    h = "1.000000000000000000000001"
    path = tmp_path / "model.json"
    path.write_text('{"model":{"field":[0,0,' + h +
                    '],"sites":[{}]},"expansion":{"kind":"high_field","order":2,"arithmetic":"quad"}}')
    for args in ({}, dict(arithmetic="quad", order=3, threads=1)):
        r = glc.run(path, **args)
        assert abs(r.energy.coefficients_decimal[0] * 2 + D(h)) < D("1e-32")
        assert r.order == args.get("order", 2)
    if "GLC_TEST_BINARY" in os.environ:
        for flags in ([], ["--arithmetic", "quad"]):
            raw = subprocess.check_output([os.environ["GLC_TEST_BINARY"], "run", path, *flags])
            assert json.loads(raw, parse_float=D)["input"]["model"]["field"][2] == D(h)
    path.write_text(path.read_text().replace('"order":2', '"order":1,"order":2'))
    with pytest.raises(ValueError, match="duplicate"):
        glc.run(path)


@wide
def test_ising_sites_and_scale_independence():
    def solve(k):
        m = glc.model(field=[2*k, 0, 0])
        a = m.add_spin(.5)
        m.add_exchange(a, a, [1], [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
        calc = glc.ising(m, axes=[Z], order=6, arithmetic="quad",
                         algorithm="sites", auxiliary_field=2)
        calc.add_excitations()
        return calc.run()
    # Auxiliary field contributes a diagonal perturbation at first order.
    assert solve(1).band_series([0]).coefficients[:2] == pytest.approx([3, -2])
    cfg = glc.load_example("tfim_square_ordered", arithmetic="quad")
    cfg["expansion"].update(algorithm="sites", order=6, excitations=True)
    with localcontext() as ctx:
        ctx.prec = 55
        coeffs = []
        for k in (1, 3, 7):
            cfg["model"]["field"] = [2*k, 0, 0]
            result = glc.run(cfg)
            coeffs.append(result.band_series([0, 0]).coefficients_decimal[6] / k**6)
        assert max(coeffs)-min(coeffs) < D("1e-28")


@wide
@pytest.mark.parametrize("storage", ["sparse", "dense"])
def test_local_product_and_coupled(storage, tmp_path):
    m = glc.model()
    a = m.add_local([[0, 0], [0, 2]], {"x": [[0, 1], [1, 0]]}, physical_spins=1)
    m.add_product(a, "x", a, "x", [1], .25)
    calc = glc.local_product(m, order=3, arithmetic="quad", wave_storage=storage)
    calc.add_dynamical_structure_factor({"x": glc.operator(a, "x")})
    calc.add_two_particle()
    result = calc.run()
    assert result.band_series([0]).coefficients[1] == pytest.approx(.5)
    assert result.pair_weight_series([[.2]])
    if storage == "dense":
        joint = exp.coupled(calc)
        path = tmp_path / "coupled.json"
        joint.save(path)
        assert exp.CoupledResult.load(path).spectrum([[.2]], cutoff=3, mesh=8) == (
            joint.spectrum([[.2]], cutoff=3, mesh=8))


@wide
def test_pair_followups_and_ordinary_precision(tmp_path):
    cfg = glc.load_example("tfim_chain_bond_dynamics", arithmetic="quad")
    cfg["expansion"].update(order=3, two_particle=True)
    wide_result = glc.run(cfg)
    ordinary = glc.run(cfg, arithmetic="floating")
    path = tmp_path / "pair.json"
    wide_result.save(path)
    restored = glc.Result.load(path)
    q = [[.17]]
    for method, kwargs in (("pair_spectrum", dict(cutoff=4, mesh=12, frequencies=[.6], eta=.1)),
                           ("pair_bound_series", dict(cutoff=4, mesh=12, fixed_cutoff=True)),
                           ("pair_weight_series", {})):
        assert getattr(wide_result, method)(q, **kwargs) == getattr(restored, method)(q, **kwargs)
    assert restored.energy.coefficients == pytest.approx(ordinary.energy.coefficients)
    assert restored.pair_spectrum(q, cutoff=4, mesh=12)[0]["response"]["sum_rule_residual"] < 1e-20


@wide
def test_ground_measurements_and_progress(tmp_path):
    progress = []
    calc = glc.high_field(chain(), order=3, arithmetic="quad", reference_fields=[[0, 0, 2]])
    calc.add_excitations()
    assert calc.run(progress=lambda *v: progress.append(v)).order == 3
    assert progress
    calc = glc.high_field(chain(), order=3, arithmetic="quad")
    r = exp.renyi_entropy(calc, planes=[([1], .5)])
    assert r.series().coefficients[2] == pytest.approx(.125)
    m = exp.frequency_moments(calc, {"x": glc.spin(X)}, powers=[0, 2])
    assert m.frequency_moment("x", 0).order == 3
    for result in (r, m):
        path = tmp_path / "saved.json"
        result.save(path)
        assert type(result).load(path)["arithmetic"] == "quad"


_pair_arithmetic = pytest.mark.parametrize("mode", ["floating", pytest.param("quad", marks=wide)])


def _pair_example(name, order):
    path = Path(__file__).resolve().parents[1] / "examples" / "python" / f"{name}.py"
    return runpy.run_path(str(path))["configuration"](order)


@_pair_arithmetic
def test_named_pair_views_preserve_solver_precision(mode, tmp_path):
    cfg = _pair_example("ising_pairs", 4)
    if mode == "quad":
        # Decimal input distinguishes an exact -3/5 from a binary64 approximation.
        j = cfg["model"]["bonds"][0]["J"]
        j[0][0] = j[1][1] = D("-0.6")
    result = glc.run(cfg, arithmetic=mode, threads=1)
    path = tmp_path / "pairs.json"
    result.save(path)
    for r in (result, glc.Result.load(path)):
        point, = r.pair_spectrum([[0]], cutoff=32, frequencies=[5, 6], eta=.1)
        bound, = point.bound_states
        assert bound.weight("B") == pytest.approx(.16)
        assert point.continuum_weight("B") == pytest.approx(.09)
        assert point.total_weight("B") == pytest.approx(.25)
        assert point.spectrum("B")[0] > point.spectrum("B", scattering_only=True)[0]
        weights, = r.pair_weight_series([[0]])
        formal, = r.pair_bound_series([[0]], order=2)
        pole, = formal.bound_states
        assert weights.total_weight("B").coefficients[0] == pytest.approx(.25)
        assert pole.weight("B").coefficients == pytest.approx([.25, 0, -.09])
        if mode == "quad":
            assert weights.total_weight("B").coefficients_decimal[0] == D(".25")
            assert abs(pole.weight("B").coefficients_decimal[2] + D(".09")) < D("1e-29")
            assert pole.energy.coefficients_decimal[0] == 5


@_pair_arithmetic
def test_isolated_pair_views_after_reload(mode, tmp_path):
    result = glc.run(_pair_example("isolated_neel", 2), arithmetic=mode, threads=1)
    path = tmp_path / "isolated.json"
    result.save(path)
    loaded = glc.Result.load(path)
    assert "isolated_pair_series" in loaded.describe()
    family = loaded.isolated_pair_series()
    # The uniform longitudinal operator is conserved. The staggered one is not.
    assert family[0]["q"] == [0, 0]
    assert family[0].total_weight("Sz").coefficients == pytest.approx((0, 0, 0), abs=1e-14)
    staggered = family[-1]
    assert staggered["q"] == [1, 0]
    assert [p.multiplicity for p in staggered.bound_states] == [1, 2, 1]
    total = staggered.total_weight("Sz")
    assert total.coefficients == pytest.approx([0, 0, 2 / 9])
    summed = sum(p.weight("Sz") for p in staggered.poles).truncate(2)
    assert summed.coefficients == pytest.approx(total.coefficients)
    if mode == "quad":
        with localcontext() as ctx:
            ctx.prec = 48
            assert abs(total.coefficients_decimal[2] - D(2) / 9) < D("1e-31")
        for pole in staggered.poles:
            assert len(pole.energy.coefficients_decimal) == pole.energy.order + 1
            weight = pole.weight("Sz")
            assert len(weight.coefficients_decimal) == weight.order + 1
