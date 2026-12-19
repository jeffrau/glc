"""Independent sequence identities and saved numerical cluster curves."""
import itertools
import math
import random

import pytest

import glc
from glc import experimental as ex


@pytest.mark.parametrize("ratio", [-.4, .6, 1.2, .3+.4j])
@pytest.mark.parametrize("scale", [1., 1e-120, 1e120, 1j])
def test_shanks_and_complex_scaling(ratio, scale):
    sums = [scale*(2+ratio**i) for i in range(7)]
    expected = 2*scale
    rows = glc.wynn_table(partial_sums=sums, cycles=1)
    assert rows["transformed_orders"] == (2, 3, 4, 5, 6)
    assert rows["eligible_fits"] == 5
    assert glc.wynn(partial_sums=iter(sums))/expected == pytest.approx(1)
    for i, row in enumerate(rows["approximants"]):
        assert row["input_orders"] == (i, i+1, i+2)
        assert row["value"]/expected == pytest.approx(1)
        assert 0 < row["min_relative_difference"] <= 2


@pytest.mark.parametrize("parity", [None, "even", "odd"])
@pytest.mark.parametrize("offset", [0, 1])
def test_two_exponentials(parity, offset):
    xs = [4+(-.6)**i+(.8)**i for i in range(offset, 11+offset)]
    assert glc.wynn(partial_sums=xs, cycles=2, parity=parity) == pytest.approx(4, abs=1e-11)
    table = glc.wynn_table(partial_sums=xs, parity=parity)
    for row in table["approximants"]:
        if row["cycles"] == 2:
            assert row["value"] == pytest.approx(4, abs=1e-11)


@pytest.mark.parametrize("parity", [None, "even", "odd"])
@pytest.mark.parametrize("complex_terms", [False, True])
def test_euler_binomial_identity(parity, complex_terms):
    # Independent binomial average of bare partial sums, all windows.
    rng = random.Random(811)
    terms = [rng.uniform(-1, 1)+(1j*rng.random() if complex_terms else 0) for _ in range(16)]
    sums = list(itertools.accumulate(terms))
    orders = [j for j in range(16) if parity is None or j % 2 == (parity == "odd")]
    table = glc.euler_table(increments=terms, parity=parity)
    assert table["eligible_fits"] == len(orders)*(len(orders)+1)//2
    for row in table["approximants"]:
        i = orders.index(row["start"])
        j = orders.index(row["order"])
        partial = [0 if not i else sums[orders[i-1]]]+[sums[k] for k in orders[i:j+1]]
        d = len(partial)-1
        expected = sum(math.comb(d, k)*x for k, x in enumerate(partial))/2**d
        assert row["terms"] == d
        assert row["value"] == pytest.approx(expected, abs=5e-15)
        if j == len(orders)-1:
            assert glc.euler(increments=terms, start=orders[i], parity=parity) == row["value"]


def test_ordinary_and_exact_series():
    s = glc.Series([1, -1, 1, -1, 1, -1, 1])
    assert s.euler(at=1, start=0) == .5
    assert s.euler(at=1, start=4) == .5
    assert s.wynn(at=1) == .5
    assert s.wynn(at=.25) == pytest.approx(.8)
    assert s.wynn(at=1j) == pytest.approx(1/(1+1j))
    assert s.euler_table(at=.5)["evaluation_point"] == .5
    assert s.wynn_table(at=.5)["approximants"][0]["order"] == 2
    assert s.coefficients == (1, -1, 1, -1, 1, -1, 1)
    c = glc.ComplexSeries([1j*x for x in s.coefficients])
    assert c.wynn(at=.5) == pytest.approx(1j/1.5)
    assert c.euler(at=1, start=0) == .5j
    e = glc.ExactSeries("a", dict(variable="x", normalization="", known_order=3,
                                  coefficients=["1", "-1", "1", "-1"]))
    with pytest.raises(TypeError, match="to_numeric"):
        glc.euler(increments=e, start=1)
    with pytest.raises(TypeError, match="to_numeric"):
        glc.wynn(partial_sums=e)
    assert e.to_numeric().wynn(at=1) == .5


def test_repeated_partial_sums_need_explicit_stride():
    s = glc.Series([1, 0, .25, 0, .0625, 0])
    with pytest.raises(ValueError, match="singular"):
        s.wynn(at=1)
    for parity, expected in (("even", (0, 2, 4)), ("odd", (1, 3, 5))):
        assert s.wynn(at=1, parity=parity) == pytest.approx(4/3)
        assert s.wynn_table(at=1, parity=parity)["input_orders"] == expected
    table = glc.wynn_table(partial_sums=[0., 0., 1., 1.5, 1.75], cycles=1)
    assert [r["eligible"] for r in table["approximants"]] == [False, True, True]
    assert table["approximants"][-1]["value"] == 2
    # Reject a singular final window even when an earlier one was usable.
    with pytest.raises(ValueError, match="singular"):
        glc.wynn(partial_sums=[0., 1., 1.5, 1.5+1e-15])


@pytest.mark.parametrize("args", [dict(partial_sums=[]), dict(partial_sums=[1, 2]),
    dict(partial_sums=[1, 2, 3], cycles=0), dict(partial_sums=[1, 2, 3], cycles=True),
    dict(partial_sums=[1, math.inf, 2]), dict(partial_sums=[1, 2, 3], parity="auto")])
def test_bad_wynn(args):
    with pytest.raises(ValueError):
        glc.wynn(**args)


def test_bad_euler():
    with pytest.raises(ValueError):
        glc.euler(increments=[1, 2], start=0, parity="odd")
    with pytest.raises(ValueError):
        glc.euler(increments=[1, math.nan], start=0)
    with pytest.raises(TypeError):
        glc.euler([1, 2], start=1)
    with pytest.raises(TypeError):
        glc.wynn(partial_sums=glc.Series([1, 2, 3]))


@pytest.mark.parametrize("scheme,first", [(ex.sites(), 1), (ex.bonds(), 0)])
def test_nlce_saved_grid(tmp_path, monkeypatch, scheme, first):
    m = glc.model(field=[.15, -.23, .19])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[1, .1, 0], [-.2, .9, 0], [0, .3, .8]])
    c = ex.nlce(m, order=6, expansion=scheme, betas=[.55, 0., 1.2, .55])
    c.add_static_structure_factor({"x": glc.spin("x"), "y": glc.spin("y")})
    raw = c.run()
    p = tmp_path/"saved.json"
    raw.save(p)
    monkeypatch.setattr(glc, "run", lambda *a, **kw: pytest.fail("solver called on saved data"))
    r = ex.NLCEResult.load(p)
    # At beta=0 heat capacity is exactly zero even with roundoff in eigenvalues.
    g = r.heat_capacity()
    for bad_index in (0, 2):
        corrupted = r.to_dict()
        del corrupted["plan"]["orders"][bad_index]
        del corrupted["increments"][bad_index]
        with pytest.raises(ValueError, match="inconsistent"):
            ex.NLCEResult(corrupted)
    assert g.orders[0] == first
    w = g.wynn(cycles=2)
    assert w.orders == tuple(range(first+4, 7))
    assert w.betas == g.betas and w.temperatures == g.temperatures
    assert w.values[-1][0] == w.values[-1][3]
    assert w.values[-1][1] is None
    assert "singular" in w.diagnostics[-1][1]["reason"]
    assert g.wynn_table()["columns"][1]["eligible_fits"] == 0
    assert g.wynn(parity="even").orders == tuple(range(4 if first == 0 else 6, 7, 2))
    e = g.euler(start=3)
    assert e.orders == (3, 4, 5, 6)
    assert g.euler_table(start=3)["columns"][0]["transformed_orders"] == e.orders
    assert e.at_order(3) == pytest.approx([(x+y)/2 for x,y in zip(g.at_order(2), g.at_order(3))])
    with pytest.raises(ValueError):
        g.euler(start=7)
    fit = g.pade(2, 1)
    assert fit.orders == (3,)
    assert fit.values[0][1] is None
    assert fit.diagnostics[0][1]["status"] == "rejected"
    tables = g.pade_table(max_degree=3)["columns"]
    for i in (0, 2, 3):
        coeff = [0]*first+[row[i] for row in g.increments]
        assert tables[i] == glc.pade_table(coeff, at=1, max_degree=3)
        actual = next(t for t in tables[i]["approximants"] if t["m"] == 2 and t["n"] == 1)
        assert fit.diagnostics[0][i]["value"] == actual["value"]
        assert fit.values[0][i] == (actual["value"] if actual["eligible"] else None)
        assert g.pade(3, 0).values[0][i] == pytest.approx(g.at_order(3)[i])
    z = r.covariance("x", "y", momentum=[.21])
    assert any(abs(v[0].imag) > 1e-8 for v in z.values)
    with pytest.raises(ValueError, match="real"):
        z.pade(2, 1)
    for fn in (lambda u: u.real, lambda u: u.imag):
        fn(z).pade(2, 1)
    assert z.euler(start=2).values[-1][0] == pytest.approx(
        glc.euler(increments=[x[0] for x in z.increments], start=2-first))
    assert z.wynn().values[-1][0] == pytest.approx(
        glc.wynn(partial_sums=[x[0] for x in z.values]))
    assert r.to_dict() == raw.to_dict()


def test_transfer_matrix():
    # Exact thermodynamic log Z/L from the eigenvalues of a 2x2 transfer matrix.
    h = .4
    m = glc.model(field=[0, 0, 2*h])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[0, 0, 0], [0, 0, 0], [0, 0, 4]])
    x = ex.nlce(m, order=10, temperatures=[.5, 1., 2.]).run().log_partition()
    exact = [-b+math.log(math.cosh(b*h)+math.sqrt(math.sinh(b*h)**2+math.exp(4*b)))
             for b in x.betas]
    for grid, max_error in ((x, .182), (x.euler(start=4), .00058), (x.wynn(), .00045),
                            (x.wynn(cycles=2), .002), (x.pade(5, 5), .000006)):
        assert max(abs(v-t) for v, t in zip(grid.at_order(10), exact)) < max_error
    # The colder point improves with one cycle and worsens with two.
    assert abs(x.wynn().values[-1][0]-exact[0]) < abs(x.wynn(cycles=2).values[-1][0]-exact[0])


@pytest.mark.parametrize("scheme,first", [(ex.sites(), 1), (ex.bonds(), 0)])
def test_single_column_ground_curves(scheme, first):
    m = glc.model(field=[1.3, 0, .7])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[.1, 0, 0], [0, .5, 0], [0, 0, 1]])
    g = ex.nlce(m, order=5, expansion=scheme, ground_state=True).run().energy
    assert g.wynn().orders == tuple(range(first+2, 6))
    assert g.wynn().at_order(5) == pytest.approx([glc.wynn(partial_sums=[x[0] for x in g.values])])
    assert g.euler(start=2).temperatures == (0.,)
    assert g.pade(3, 2).betas == (math.inf,)
    assert g.euler(start=2).at_order(5) == pytest.approx(
        [glc.euler(increments=[x[0] for x in g.increments], start=2-first)])
