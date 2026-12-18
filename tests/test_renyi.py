"""Integer Rényi series on arbitrary spatial cuts."""
import json

import pytest

import glc
from glc.experimental import RenyiResult, renyi_entropy

XX = [[-4,0,0],[0,0,0],[0,0,0]]
ZZ = [[0,0,0],[0,0,0],[0,0,-4]]
Z = [0,0,1]


def planes(dim, number=1):
    return [([int(i==j) for j in range(dim)],.5) for i in range(number)]


def tfim(dim, high, order, *, limits=None, algorithm=None):
    cell = glc.unit_cell(*(axis for axis,_ in planes(dim,dim)))
    cell.add_site([0]*dim)
    m = glc.model(cell,spin=.5,field=[2,0,0])
    m.add_exchange(glc.neighbours(cell),ZZ)
    if high:
        return glc.high_field(m,order=order,limits=limits,algorithm=algorithm)
    return glc.ising(m,axes=[Z],order=order,limits=limits,algorithm=algorithm)


def dimer(delta, *, order=6, limits=None, symmetry=False, pos=None):
    d = len(delta)
    m = glc.model(glc.unit_cell(*(axis for axis,_ in planes(d,d))),field=[0,0,2])
    a,b = m.add_spin(.5),m.add_spin(.5,pos if pos is not None else [0]*d)
    m.add_exchange(a,b,delta,XX)
    return glc.high_field(m,order=order,limits=limits,symmetry=symmetry)


def test_en02_high_field():
    # Singh, Melko and Oitmaa, arXiv:1204.1340, Tables I and III.
    c = tfim(2,True,8)
    s = renyi_entropy(c,planes=planes(2),threads=1)
    assert s.series().coefficients == pytest.approx(
        (0,0,.125,0,.4921875,0,2.38053385,0,14.0315145),abs=2e-8,rel=0)
    r = renyi_entropy(c,planes=planes(2,2),threads=2 if glc.has_openmp else 1)
    # The paper's difference uses two opposite quadrants. Compare their
    # sum to the printed series while retaining the per-corner answer.
    assert r.series().coefficients[4] == pytest.approx(-7/64,abs=2e-15)
    assert [2*x for x in r.series().coefficients] == pytest.approx(
        (0,0,0,0,-.21875,0,-1.578125,0,-12.1454976),abs=5e-8,rel=0)


def test_en02_low_field():
    c = tfim(2,False,10)
    s = renyi_entropy(c,planes=planes(2))
    # Table II differs from the analytic two-site result already at h^4.
    # The ED suite checks both leading powers using frozen links and triples.
    assert s.series().coefficients[:7] == pytest.approx(
        (0,0,0,0,1/18432,0,2.966986762152778e-6),rel=0,abs=2e-18)
    assert abs(s.series().coefficients[4]-5.425349e-5) > 1e-11
    r = renyi_entropy(c,planes=planes(2,2))
    # Compare to Table IV at the printed half-places. Keep the last
    # digit disagreements visible, including the sign of each residual.
    two = [2*x for x in r.series().coefficients[6::2]]
    printed = [-4.23855252e-7, -7.99438098e-8, -9.17332192e-9]
    errors = [x-y for x,y in zip(two,printed)]
    assert abs(errors[0]) <= 5e-16
    assert -2e-16 < errors[1] < -5e-17
    assert -2e-17 < errors[2] < -5e-18


@pytest.mark.parametrize("index",[2,3,6,10])
def test_cubic_leading_terms(index):
    for high,degree,factor in [(True,2,16),(False,4,2025)]:
        r = renyi_entropy(tfim(3,high,degree),planes=planes(3),indices=[index])
        scale = 1 if high else 4**degree  # EN09 expands in h/(4J)
        assert scale*r.series(index).coefficients[degree] == pytest.approx(
            index/(index-1)/factor,rel=1e-13)


def test_cubic_edge_and_corner():
    c = tfim(3,False,8)
    for p,first,expected in [(2,6,-2.1870888273004697e-9),(3,8,2.492538732965117e-11)]:
        r = renyi_entropy(c,planes=planes(3,p),indices=[2,6,10])
        assert r.series().coefficients[:first] == pytest.approx([0]*first,abs=1e-18)
        assert r.series().coefficients[first] == pytest.approx(expected,abs=1e-18)
        assert r.series(10).coefficients[first] == pytest.approx(expected*5/9,abs=1e-18)


def test_mask_multiplicity_and_order(tmp_path):
    # Exact dimer purity = (1+1/(1+lambda^2/4))/2. Three translations
    # cross, even though all cuts induce the same two complementary masks.
    c = dimer([3])
    cfg = c.request()
    r = renyi_entropy(c,planes=planes(1),indices=[10,2,3])
    assert r.indices == (10,2,3) and r["cut_masks"] == 1 and c.request() == cfg
    expected = [0 if k%2 or not k else 3*(-1)**(k//2+1)*(4**(-k//2)-8**(-k//2))/(k//2)
                for k in range(7)]
    assert r.series().coefficients == pytest.approx(expected,rel=0,abs=1e-15)
    assert r.series(3).coefficients[2] == pytest.approx(3*3/32)
    assert r.series(2).variable == "lambda"
    with pytest.raises(ValueError,match="not requested"):
        r.series(6)
    path = tmp_path/"renyi.json"
    r.save(path)
    assert RenyiResult.load(path).series(10).coefficients == r.series(10).coefficients
    with pytest.raises(ValueError,match="RenyiResult"):
        glc.Result.load(path)
    broken = json.loads(path.read_text())
    broken["renyi_entropy"]["coefficients"]["3"].pop()
    with pytest.raises(ValueError,match="length"):
        RenyiResult(broken)


def test_terminations_and_tilted_normals():
    cfg = dimer([0,0],pos=[.25,.25])
    for normal,offset,multiple in [([1,0],.75,0),([1,0],.25,1),([1,0],1.25,1),
                                    ([3,2],.1,2),([-3,-2],-.1,2)]:
        r = renyi_entropy(cfg,planes=[(normal,offset)])
        assert r.series().coefficients[2] == multiple/8
    # The two projections of a translation have equal parity. Of the
    # four nominal placements of a length-two dimer only two are physical.
    tilted = [([1,1],.5),([1,-1],.5)]
    assert renyi_entropy(dimer([2,0]),planes=tilted).series().coefficients[2] == -1/8
    assert renyi_entropy(dimer([1,0]),planes=tilted).series().coefficients[2] == -1/16
    tilted[1] = ([1,-1],1.5)
    assert renyi_entropy(dimer([1,0]),planes=tilted).series().coefficients == (0,)*7
    assert renyi_entropy(dimer([1,1,1]),planes=planes(3,3)).series().coefficients[2] == 1/32


@pytest.mark.parametrize("high",[True,False])
def test_unrestricted_and_parallel(high):
    c = tfim(2,high,4)
    u = tfim(2,high,4,limits={"selection_rules":False})
    for p in [1,2]:
        kwargs = dict(planes=planes(2,p),indices=[2,3,6,10])
        fast = renyi_entropy(c,**kwargs)
        full = renyi_entropy(u,**kwargs)
        assert fast["cluster_count"] < full["cluster_count"]
        if glc.has_openmp:
            par = renyi_entropy(c,threads=2,**kwargs)
        for i in fast.indices:
            assert fast.series(i).coefficients == pytest.approx(
                full.series(i).coefficients,rel=0,abs=1e-15)
            if glc.has_openmp:
                assert fast.series(i).coefficients == par.series(i).coefficients


def test_arbitrary_local_sites_and_analytic_limits():
    m = glc.model()
    x = [[0,1],[1,0]]
    a = m.add_local([[0,0],[0,2]],{"x":x})
    b = m.add_local([[0,0,0],[0,2,0],[0,0,5]],{"q":[[0,1j,0],[-1j,0,0],[0,0,0]]},
                    position=[.5])
    m.add_product(a,"x",b,"q",[0],1.)
    c = glc.local_product(m,order=6)
    for order in [0,1,6]:
        cfg = glc.local_product(m,order=order)
        for i in [2,3,10]:
            assert renyi_entropy(cfg,planes=planes(1),indices=[i]).series(i).coefficients == (
                renyi_entropy(dimer([1],order=order),planes=planes(1),indices=[i])
                .series(i).coefficients)
    assert renyi_entropy(c,planes=[([1],.75)]).series().coefficients == (0,)*7


def test_grouped_split_rejected_and_honest_reference():
    m = glc.model(field=[0,0,1])
    a,b = m.add_spin(.5),m.add_spin(.5,[.4])
    m.add_exchange(a,b,[0],XX)
    c = glc.local_product(m,order=4,blocks=[[a,b]])
    assert renyi_entropy(c,planes=planes(1)).series().coefficients == (0,)*5
    for offset in [.3,1.3]:
        with pytest.raises((RuntimeError,ValueError),match="splits"):
            renyi_entropy(c,planes=[([1],offset)])
    m = glc.model(field=[.2,0,0])
    a,b = m.add_spin(.5),m.add_spin(.5,[.2])
    m.add_exchange(a,b,[0],ZZ)
    with pytest.raises((ValueError,RuntimeError),match="ground|reference|vacuum"):
        renyi_entropy(glc.ising(m,axes=[Z,Z],order=4),planes=planes(1))


@pytest.mark.parametrize("indices", [[],[1],[0],[True],[2,2],[2.5]])
def test_invalid_index(indices):
    with pytest.raises(ValueError):
        renyi_entropy(dimer([1]),planes=planes(1),indices=indices)


@pytest.mark.parametrize("cuts", [[],[([2,0],.3)],[([1,0],True)],[([1.,0],0)],
                                    [([0],.1)],[([1,0],.5),([-1,0],.4)]])
def test_invalid_cuts(cuts):
    with pytest.raises((ValueError,RuntimeError)):
        renyi_entropy(dimer([1,1]),planes=cuts)


@pytest.mark.parametrize("limit", ["max_states","max_support_workspace_bytes","max_local_workspace_bytes"])
def test_memory_checks(limit):
    with pytest.raises((RuntimeError,ValueError),match=limit):
        renyi_entropy(dimer([1],limits={limit:1}),planes=planes(1))


def test_general_complex_mixed_axes_and_tilted_control():
    # The parity filter must accept conditional one-end changes as well
    # as pair transitions, with no assumption of real matrix elements.
    m = glc.model(field=[.17,-.31,2])
    a = m.add_spin(.5)
    b = m.add_spin(.5,[.4],field=[.2,.1,1.1])
    j = [[.1,.15,.23],[-.27,.07,0],[.24,.16,-.31]]
    m.add_exchange(a,b,[0],j)
    m.add_exchange(b,a,[1],j)
    refs = [[0,0,1.5],[0,1,0]]
    controls = [glc.high_field(m,order=4,reference_fields=refs,algorithm="clusters"),
                glc.high_field(m,order=4,reference_fields=refs,algorithm="sites"),
                glc.high_field(m,order=4,reference_fields=refs,limits={"selection_rules":False})]
    for offset in [.2,.7]:
        results = [renyi_entropy(c,planes=[([1],offset)],indices=[2,3]) for c in controls]
        for i in (2,3):
            assert abs(results[0].series(i).coefficients[3]) > 1e-7
            for other in results[1:]:
                assert other.series(i).coefficients == pytest.approx(
                    results[0].series(i).coefficients,abs=1e-14,rel=0)


def test_disconnected_additivity():
    m = glc.model(field=[0,0,2])
    for unused in range(2):
        a,b = m.add_spin(.5),m.add_spin(.5,[.5])
        m.add_exchange(a,b,[0],XX)
    for i in [2,6,10]:
        two = renyi_entropy(glc.high_field(m,order=6),planes=planes(1),indices=[i])
        one = renyi_entropy(dimer([1]),planes=planes(1),indices=[i])
        assert two.series(i).coefficients == pytest.approx([2*x for x in one.series(i).coefficients])


def test_incompatible_requests():
    with pytest.raises(ValueError,match="translations"):
        renyi_entropy(dimer([1],symmetry=True),planes=planes(1))
    c = dimer([1])
    c.add_excitations()
    with pytest.raises(ValueError,match="other measurements"):
        renyi_entropy(c,planes=planes(1))
    m = glc.model(field=[.2,0,1])
    m.add_spin(.5)
    for bad in [glc.high_temperature(m,order=2),glc.ising(m,axes=[Z],order=2,arithmetic="rational")]:
        with pytest.raises(ValueError,match="floating"):
            renyi_entropy(bad,planes=planes(1))
