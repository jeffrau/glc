"""Equal-time component means and correlations on all static solver paths."""
import copy
import csv
from fractions import Fraction
from pathlib import Path
import runpy

import pytest
import glc

root = Path(__file__).resolve().parents[1]
xxz = runpy.run_path(str(root/"examples/python/equal_time.py"))["xxz"]


def coeff(row):
    assert row["known_order"] == len(row["coefficients"])-1
    return tuple(complex(*v) for v in row["coefficients"])


@pytest.mark.parametrize("kind", ["high_field", "local_product"])
def test_polarized_and_ordered(kind, tmp_path):
    probes = [dict(kind="spin", direction=v) for v in ([1,0,0], [0,1,0], [0,0,1])]
    pairs = [dict(a=2, b=2, delta=[1000000]), dict(a=0, b=1, delta=[0]),
             dict(a=1, b=0, delta=[0]), dict(a=0, b=1, delta=[0])]
    cfg = dict(model=dict(sites=[{}], field=[0,0,2]), expansion=dict(kind=kind, order=3),
               static_structure=dict(probes=probes, pairs=pairs, momenta=[[0]]))
    r = glc.run(cfg)
    data = r["static_structure"]
    assert [coeff(v)[0] for v in data["means"]] == pytest.approx([0, 0, .5])
    for entry, value in zip(data["correlations"], [.25, .25j, -.25j, .25j], strict=True):
        assert coeff(entry) == pytest.approx([value,0,0,0])
    assert r.series("static_structure_q0_probe2").coefficients == pytest.approx([0]*4)
    path = tmp_path/"result.json"
    r.save(path)
    saved = glc.Result.load(path)
    assert saved.correlation(2, 2, [-99999]) == pytest.approx([.25,0,0,0])
    assert saved.correlation(0, 1) == pytest.approx([.25j,0,0,0])


@pytest.mark.parametrize("algorithm", ["sites", "clusters"])
def test_direct_bond_and_unchanged_enumeration(algorithm):
    cfg = xxz(4)
    cfg["expansion"]["algorithm"] = algorithm
    r = glc.run(cfg)
    assert r.correlation(0, 0) == pytest.approx([.25,0,0,0,0])
    direct = copy.deepcopy(cfg)
    direct.pop("static_structure")
    direct["model"]["bonds"].append(dict(a=0,b=0,delta=[2],J=[[0]*3]*3))
    direct["observable"] = dict(kind="bond",bond_indices=[2],tensor=[[0,0,0],[0,0,0],[0,0,1]])
    assert r.correlation(0, 0, [2]) == pytest.approx(glc.run(direct).series("observable_per_cell").coefficients)
    cfg["static_structure"].pop("pairs")
    control = glc.run(cfg)
    cfg["static_structure"]["pairs"] = [dict(a=0,b=i%2,delta=[i//2]) for i in range(80)]
    extended = glc.run(cfg)
    for s in (r, extended):
        assert control["cluster_count"] == s["cluster_count"]
        for k in ("finite_solves", "graph_hits", "max_states"):
            assert control["static_calculation"][k] == s["static_calculation"][k]
        for k in ("means", "covariance", "momenta"):
            assert control["static_structure"][k] == s["static_structure"][k]
    assert "correlations" not in control["static_structure"]
    assert len(extended["static_structure"]["correlations"]) == 80
    assert control.correlation(0, 0, [2]) == pytest.approx(r.correlation(0, 0, [2]))
    # The opposite sublattice means cancel in a uniform cell average.
    a, b = [coeff(row) for row in control["static_structure"]["means"]]
    assert a == pytest.approx([.5,0,-.5,0,-.125])
    assert b == pytest.approx([-z for z in a])
    assert control.correlation(0, 1, [99]) == pytest.approx([-.25,0,.5,0,-.125])


def test_inequivalent_and_symmetry_transport():
    cfg = xxz(4)
    cfg["static_structure"]["probes"][0]["weights"] = [2,3]
    for algorithm in ("clusters", "sites"):
        cfg["expansion"]["algorithm"] = algorithm
        a = glc.run(cfg, symmetry=False)
        assert a.correlation(0, 1, [99]) == pytest.approx([-1.5,0,3,0,-.75])
        assert a.correlation(1, 1) == pytest.approx([2.25,0,0,0,0])
        if glc.has_spglib:
            cfg["symmetry"] = dict(enabled=True,action="spin_space",antiunitary=True)
            b = glc.run(cfg)
            for i in (0,1):
                for j in (0,1):
                    for d in (-2,0,1,99):
                        assert a.correlation(i,j,[d]) == pytest.approx(b.correlation(i,j,[d]))


@pytest.mark.parametrize("pair", [dict(a=-1,b=1,delta=[0]), dict(a=0,b=2,delta=[0]),
    dict(a=0,b=0,delta=[0,1]), dict(a=0,b=0,delta=[.5]), dict(a=True,b=0,delta=[1]),
    dict(a=0,b=0,delta=[]), dict(a=0,b=0), dict(a=0,b=0,delta=[2**40])])
def test_bad_static_pairs(pair):
    with pytest.raises(ValueError, match="static pair"):
        glc.run(xxz(2, pairs=[pair]))


@pytest.mark.parametrize("transverse, order", [(False,18), (True,16)])
def test_i006_table_ii(transverse,order):
    # Keep the routine test small. scripts/check_equal_time.py checks all 34
    # printed entries and both order-22 series against independent fractions.
    key = "transverse_exact" if transverse else "exact"
    with (root/"tests/fixtures/i006-chain.csv").open() as stream:
        expected = {int(v["power"]): float(Fraction(v[key])) for v in csv.DictReader(stream)}
    r = glc.run(xxz(order, transverse=transverse))
    row, = r["static_structure"]["correlations"]
    assert row["known_order"] == order and len(expected) == 12
    assert [4*v for v in coeff(row)] == pytest.approx(
        [expected.get(n, 0.) for n in range(order+1)], abs=2e-13, rel=0)
    assert r.correlation(0,0) == pytest.approx([.25]+[0]*order, abs=2e-13, rel=0)


@pytest.mark.parametrize("spin", [1, 2])
@pytest.mark.parametrize("direction", [[1,0,0], [0,1,0], [.6,.3,-.7], None])
def test_transverse_and_mixed_sites_against_interactions(spin,direction):
    # Complex exchange and noncollinear probe components in the local frame.
    # Include a spin-one matrix that also changes a local level by two.
    cfg = xxz(4, transverse=True)
    cfg["symmetry"] = dict(enabled=False)
    for site in cfg["model"]["sites"]:
        site["twice_spin"] = spin
    for i,bond in enumerate(cfg["model"]["bonds"]):
        bond["J"] = [[.6,.16,0],[-.19,.32+i*.1,0],[0,0,1]]
    if direction:
        probe = dict(kind="spin", direction=direction, weights=[1.,-.75])
    else:
        m = [[.8,.2j,-.3],[-.2j,-.5,.15+.14j],[-.3,.15-.14j,.4]]
        m = [[[z.real,z.imag] for z in row[:spin+1]] for row in m[:spin+1]]
        probe = dict(kind="onsite", matrices=[m,m])
    cfg["static_structure"].update(probes=[probe], momenta=[[.17],[.5]])
    cfg["expansion"]["algorithm"] = "clusters"
    reference = glc.run(cfg)
    cfg["expansion"]["algorithm"] = "sites"
    for compact in (True,False):
        cfg["limits"].update(compact_states=compact,selection_rules=compact)
        r = glc.run(cfg)
        for i in (0,1):
            assert coeff(r["static_structure"]["means"][i]) == pytest.approx(
                coeff(reference["static_structure"]["means"][i]), abs=2e-13, rel=0)
            for j in (0,1):
                for d in (-3,-2,-1,0,1,2,3):
                    assert r.correlation(i,j,[d]) == pytest.approx(
                        reference.correlation(i,j,[d]), abs=2e-13, rel=0)
            name = f"static_structure_q{i}_probe0"
            assert r.series(name).coefficients == pytest.approx(
                reference.series(name).coefficients, abs=2e-13, rel=0)


def test_transverse_contact_and_order_limits():
    cfg = xxz(0,transverse=True)
    r = glc.run(cfg)
    assert r.correlation(0,0) == pytest.approx([.25])
    assert r.correlation(0,1) == pytest.approx([0.])
    # N+1 sites contribute even at the first nonzero power.
    cfg = xxz(1,transverse=True)
    assert glc.run(cfg).correlation(0,1) == pytest.approx([0.,-.25])
    # A zero-interaction model tests the caps with negligible allocation.
    cfg["model"]["bonds"] = []
    cfg["expansion"]["order"] = 22
    assert len(glc.run(cfg).correlation(0,0)) == 23
    cfg["expansion"]["order"] = 23
    with pytest.raises(ValueError,match="static order"):
        glc.run(cfg)
    cfg["expansion"]["algorithm"] = "clusters"
    cfg["expansion"]["order"] = 20
    cfg["model"]["field"] = [0,0,1]
    cfg["expansion"]["reference_axes"] = [[0,0,1],[0,0,1]]
    assert len(glc.run(cfg).correlation(0,0)) == 21
    cfg["static_response"] = dict(A=dict(kind="spin",direction=[1,0,0]))
    with pytest.raises(ValueError, match="static order"):
        glc.run(cfg)
