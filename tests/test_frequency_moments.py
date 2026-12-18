"""Raw infinite-temperature moments, normalization and general operator inputs."""
import json
import math
import os
import subprocess

import pytest
import glc


def solve(m, order, **options):
    calc = glc.frequency_moments(m, order=order, **options)
    calc.add_observable("z", glc.spin([0, 0, 2]))
    return calc.run(threads=1)


# Roldan, McCoy and Perk, Physica A 136, 255 (1986), Table I.
# H=-sum sigma_i.sigma_{i+1}/2, probe sigma^z. One row for each power.
TABLE = (
    (1,),
    (4, -2),
    (44, -28, 6),
    (652, -456, 150, -20),
    (11636, -8464, 3304, -728, 70),
    (242816, -177424, 73200, -20292, 3360, -252),
    (5896200, -4199416, 1677302, -525316, 113454, -15048, 924),
    (166988876, -112473076, 39475150, -13331916, 3369938, -597168, 66066, -3432),
    (5522663076, -3410887248, 908113680, -335808000, 94555188, -20045896,
     3013868, -286000, 12870),
)


@pytest.mark.parametrize("backend", ["spin", "local"])
def test_chain_all_distances(backend):
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], -2)
    r = solve(m, 16, backend=backend)
    for j in range(-9, 10):
        coeff = r.frequency_correlation("z", delta=[j])
        assert coeff[1::2] == (0,)*8
        assert coeff[::2] == tuple(row[abs(j)] if abs(j)<len(row) else 0 for row in TABLE)
    assert r.frequency_moments("z") == (1,)+(0,)*16  # total magnetization
    for q in (.125, .313):
        expected = [row[0]+2*sum(v*math.cos(2*math.pi*q*j)
                                 for j, v in enumerate(row[1:], 1)) for row in TABLE]
        assert r.frequency_moments("z", momentum=[q])[::2] == pytest.approx(expected)
    assert len(r["frequency_moments"]["strings"]) == 9


@pytest.mark.parametrize("spin", [.5, 1, 1.5, 2])
def test_odd_cross_moments_and_polarization(spin):
    m = glc.model(field=[0, 0, 2])
    m.add_spin(spin)
    c = glc.frequency_moments(m, order=7)
    c.add_observable(glc.cartesian_spins(prefix=""))
    visits = []
    r = c.run(progress=lambda depth, count: visits.append(depth))
    assert visits == list(range(5))
    scale = spin*(spin+1)/3
    xy = [1j*scale*2**k if k%2 else 0 for k in range(8)]
    assert r.frequency_correlation("x", "y") == pytest.approx(xy, abs=1e-13)
    for values in (r.frequency_correlation("x", "y"), r.frequency_moments("x", "y")):
        assert isinstance(values, tuple)
        assert values.real == pytest.approx([v.real for v in xy])
        assert values.imag == pytest.approx([v.imag for v in xy])
    assert r.frequency_moments("y", "x") == pytest.approx([-v for v in xy])
    assert r.frequency_moments({"x":1, "y":1j}) == pytest.approx(
        [2*scale*(-2)**k for k in range(8)])
    assert r.frequency_moments("z") == pytest.approx([scale]+[0]*7)


def test_local_nonhermitian_and_mean():
    m = glc.model()
    a = m.add_local([[3,0,0],[0,5,0],[0,0,8]],
                    {"Q":[[2,0,0],[0,2,0],[1j,0,2]]}, v=[[1,0,0],[0,0,0],[0,0,0]])
    calc = glc.frequency_moments(m, order=5)
    calc.add_observable("q", glc.operator(a, "Q"))
    r = calc.run()
    raw = [4**k/3 for k in range(6)]
    assert r.frequency_correlation("q", connected=True) == pytest.approx(raw)
    assert r.frequency_correlation("q") == pytest.approx([raw[0]+4, *raw[1:]])
    assert r.frequency_correlation("q", delta=[-5]) == (4,0,0,0,0,0)
    assert r.frequency_moments("q", per="cell") == pytest.approx(raw)
    with pytest.raises(ValueError, match="per='cell'"):
        r.frequency_moments("q")


def test_grouped_origins_g_tensor_and_asymmetric_links(tmp_path):
    m = glc.model(field=[.04, .01, .3])
    a = m.add_spin(.5, [0], g=[[1,.2,0],[0,1,.4],[0,0,1]])
    b = m.add_spin(.5, [.35], field=[.1, -.1, .2])
    j = [[.37, -.1, 0], [.12, .2, .03], [.1, 0, -.22]]
    m.add_exchange(a, b, [0], j)
    m.add_exchange(b, a, [1], -.18)
    probes = dict(x=glc.moment([.4, .3, .8]),
                  B=glc.bond_operator(m.cell.bond(a, b, [0]), j))
    results = []
    for kwargs in ({}, dict(backend="local"), dict(blocks=[[a, b.at([-1])]])):
        c = glc.frequency_moments(m, order=6, **kwargs)
        c.add_observable(probes)
        r = c.run()
        assert "frequency_correlation" in r.describe()
        path = tmp_path/"saved.json"
        r.save(path)
        saved = glc.Result.load(path)
        values = []
        for u,v in (("B", "x"), ("B", "B"), ("x", "B"), (("x", 0), ("x", 1))):
            for q in ([.26], [-.41]):
                values.extend(saved.frequency_moments(u, v, momentum=q))
            for d in range(-2, 3):
                values.extend(saved.frequency_correlation(u, v, delta=[d]))
        assert r.frequency_correlation(("x",a), ("x",b), [1]) == pytest.approx(
            saved.frequency_correlation(("x",0), ("x",1), [1]))
        results.append(values)
    for v in results[1:]:
        assert v == pytest.approx(results[0], abs=2e-14, rel=1e-12)


def test_xyz_polynomial_and_invariant_under_constant_shift():
    for shift in (0., 1200.):
        m = glc.model()
        a = m.add_spin(.5, onsite=[[shift,0],[0,shift]])
        x,y,z = .75,-.25,.5
        m.add_exchange(a,a,[1],[[-2*x,0,0],[0,-2*y,0],[0,0,-2*z]])
        r = solve(m,4)
        assert r.frequency_correlation("z") == pytest.approx(
            [1,0,2*(x*x+y*y),0,4*(2*(x**4+y**4)+5*x*x*y*y+(x*x+y*y)*z*z)])
        assert r.frequency_correlation("z",delta=[1]) == pytest.approx(
            [0,0,-2*x*y,0,-4*x*y*(3*(x*x+y*y)+z*z)])
        assert r.frequency_correlation("z",delta=[2])[4] == pytest.approx(6*x*x*y*y)


def test_product_identity_reanchors_the_source():
    m = glc.model()
    a = m.add_local([[0,0],[0,1]], {"I":[[1,0],[0,1]], "X":[[0,1],[1,0]]})
    link = m.cell.bond(a, a, [3])
    c = glc.frequency_moments(m,order=4)
    c.add_observable({"a":glc.product(link,"I","X"), "b":glc.operator(a,"X")})
    r = c.run()
    assert r.frequency_correlation("a","b",[3]) == (1,0,1,0,1)
    assert r.frequency_correlation("a","b",[-3]) == (0,)*5
    # Physical X is in cell three. The product probe is at the midpoint.
    assert r.frequency_moments("a","b",momentum=[.5],per="cell")[2] == pytest.approx(-1j)


def test_local_ladder_adjoint_pair_and_hybrid():
    m = glc.model()
    a = m.add_local([[0,0],[0,0]], {"p":[[0,1],[0,0]], "m":[[0,0],[1,0]],"z":[[1,0],[0,-1]]})
    b = m.add_spin(.5)
    m.add_product(a,"p",b,"sx",[0],.25j)
    m.add_product(a,"m",b,"sx",[0],-.25j)
    c = glc.frequency_moments(m,order=6)
    c.add_observable("z",glc.operator(a,"z"))
    assert c.run().frequency_correlation("z") == pytest.approx(
        [.25**k if k%2==0 else 0 for k in range(7)])


@pytest.mark.parametrize("backend", ["spin","local"])
def test_long_range_translations_in_three_dimensions(backend):
    # Each undirected exchange J contributes J^2 to the onsite M2 for
    # sigma_z and -J^2/2 at each of the two neighbouring translations.
    m = glc.model(glc.unit_cell([1,0,0], [0,1,0], [0,0,1]))
    a = m.add_spin(.5)
    terms = [([0,-2,1], .5), ([2,1,0], -.75), ([1,0,-1], 1.)]
    for d, j in terms:
        m.add_exchange(a, a, d, j)
    r = solve(m, 4, backend=backend)
    assert r.frequency_correlation("z")[2] == sum(j*j for d,j in terms)
    q = [.13,.31,-.12]
    expected = 0
    for d,j in terms:
        for sign in (1,-1):
            assert r.frequency_correlation("z", delta=[sign*x for x in d])[2] == -.5*j*j
        expected += j*j*(1-math.cos(2*math.pi*sum(x*y for x,y in zip(q,d))))
    assert r.frequency_moments("z", momentum=q)[2] == pytest.approx(expected)


def test_second_and_fourth_moments_from_thermal_response():
    m = glc.model()
    a = m.add_spin(.5)
    b = m.add_spin(.5)
    m.add_exchange(a,b,[0],[[.8,0,0],[0,-.3,0],[0,0,.2]])
    z = glc.spin([0,0,1],weights=[1,0])
    # i[H,Sz_a] is a Hermitian two-site probe on this dimer.
    current = glc.bond_operator(m.cell.bond(a,b,[0]),[[0,.3,0],[.8,0,0],[0,0,0]])
    calc = glc.high_temperature(m,order=4)
    calc.add_observable(dict(z=z,current=current))
    calc.add_covariances()
    thermal = calc.run()
    calc = glc.frequency_moments(m,order=4)
    calc.add_observable("z",z)
    moments = calc.run().frequency_moments("z")
    for k,name in ((2,"z"),(4,"current")):
        difference = thermal.variance(name).coefficients[2] - thermal.susceptibility(name).coefficients[3]
        assert moments[k] == pytest.approx(12*difference, abs=1e-14)
        assert moments[k].real > 0


def test_validation_and_budget():
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a,a,[1],-2)
    with pytest.raises(ValueError,match="local backend"):
        glc.frequency_moments(m,order=4,blocks=[[a]],backend="typo")
    c = glc.frequency_moments(m,order=4)
    with pytest.raises(ValueError,match="probe"):
        c.run()
    with pytest.raises(ValueError):
        c.add_excitations()
    with pytest.raises(ValueError):
        c.add_static_structure_factor({"x":glc.spin([1,0,0])})
    c.add_observable("z",glc.spin([0,0,1]))
    for kwargs in (dict(threads=2),dict(arithmetic="rational"),dict(symmetry=True)):
        with pytest.raises((RuntimeError,ValueError)):
            glc.run(c.request(),**kwargs)
    with pytest.raises((RuntimeError,ValueError),match="max_support_workspace_bytes"):
        solve(m,12,limits={"max_support_workspace_bytes":2048})
    with pytest.raises(ValueError):
        c.run().frequency_correlation("z",delta=[0,1])
    with pytest.raises(KeyError):
        c.run().frequency_moments("bad")
    cfg = c.request()
    cfg["expansion"]["kind"] = "high_temperature"
    with pytest.raises((RuntimeError,ValueError),match="standalone"):
        glc.run(cfg)


def test_cli_zero_order_and_override(tmp_path):
    if not os.getenv("GLC_TEST_BINARY"):
        pytest.skip("no CLI in this build")
    m = glc.model()
    m.add_spin(.5)
    c = glc.frequency_moments(m,order=0)
    c.add_observable("z",glc.spin([0,0,2]))
    assert c.run().frequency_correlation("z") == (1,)
    path = tmp_path/"input.json"
    path.write_text(json.dumps(glc.native_input(c.request())))
    doc = json.loads(subprocess.check_output([os.environ["GLC_TEST_BINARY"],"run",str(path),"--order","6"]))
    assert doc["frequency_moments"] == glc.run(c.request(),order=6)["frequency_moments"]


@pytest.mark.skipif(not glc.has_quad, reason="requires GLC_WITH_QUAD")
@pytest.mark.parametrize("epsilon", [0., 1.e-8])
def test_frequency_reduction_before_narrowing(tmp_path, epsilon):
    from fractions import Fraction as F

    m = glc.model()
    a = m.add_spin(1)
    m.add_exchange(a, a, [1], [[2,0,0], [0,2,0], [0,0,2*(1+epsilon)]])
    c = glc.frequency_moments(m, order=6, arithmetic="quad")
    c.add_observable("x", glc.spin([1, 0, 0]))
    r = c.run(threads=1)
    r.save(tmp_path/"moments.json")
    # Use the exact sum of the saved decimal rows as a reader oracle.
    rows = r.to_decimal_dict()["frequency_moments"]["covariance"]
    for turns in [0, .25, .5]:
        parts = [(1j**(round(4*turns)*row["delta"][0]), row["coefficients"][6])
                 for row in rows]
        expected = complex(sum(F(w.real)*F(x)-F(w.imag)*F(y) for w,(x,y) in parts),
                           sum(F(w.real)*F(y)+F(w.imag)*F(x) for w,(x,y) in parts))
        if turns == 0:
            if epsilon:
                assert 6.e-13 < expected.real < 8.e-13
            else:
                assert abs(expected) < 1.e-25
        for result in (r, glc.Result.load(tmp_path/"moments.json")):
            assert result.frequency_moments("x", momentum=[turns])[6] == expected
            assert result.frequency_moments({"x": 1+1j}, "x", momentum=[turns])[6] == (1-1j)*expected
