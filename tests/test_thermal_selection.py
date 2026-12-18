"""Selected thermal sources share the same geometry and partition function."""
from itertools import product
import pytest
import glc

J = [[.4, .1, .07], [-.16, -.23, .12], [.06, -.08, .55]]
B = [[0., .7, .07], [-.2, .13, .12], [.06, -.08, .35]]


def same(series, expected):
    assert series.variable == expected.variable == "beta"
    assert series.coefficients == pytest.approx(expected.coefficients, abs=5e-14, rel=5e-14)


@pytest.mark.parametrize("backend", ["spin", "local", "classical", "scalar"])
@pytest.mark.parametrize("mode", ["floating", "quad"])
@pytest.mark.parametrize("half", [False, True])
def test_sparse_responses(backend, mode, half, tmp_path):
    if mode == "quad" and not glc.has_quad:
        pytest.skip("no binary128")
    classical = backend in ("classical", "scalar")
    spec = {"scalar":glc.classical_ising(axis=[1,2,3]),
            "classical":glc.classical_heisenberg()}.get(backend,.5)
    m = glc.model(field=[.16, -.18, .33])
    a = m.add_spin(spec)
    b = m.add_spin(spec, [.25])
    e = m.cell.bond(a,b,[0])
    m.add_exchange(e, J)
    q = dict(x=glc.spin([1,0,0]), y=glc.spin([0,1,0], weights=[.5,-1]),
             b=glc.bond_operator(e,B), j=glc.bond_operator(e,J))
    def setup():
        return glc.high_temperature(m, order=4, backend=None if classical else backend,
                                    arithmetic=mode,
                                    limits={} if classical else {"thermal_half_powers":half})
    all_sources = setup()
    all_sources.add_observable(q)
    full = all_sources.run()
    c = setup()
    c.add_expectation(q)
    means = c.run()
    same(means.energy, full.energy)
    assert not any(k.startswith("susceptibility") for k in means.series_names)
    assert means["thermal_response"]["selected_susceptibilities"] == []
    for a in q:
        same(means.expectation(a), full.expectation(a))
    for a,b in (("x","y"), ("b","j"), ("x","b")):
        c.add_susceptibility(b,a)
    c.add_susceptibility("x")
    r = c.run()
    assert r.observable_names == tuple(q)
    f = tmp_path/"selected.json"
    r.save(f)
    r = glc.Result.load(f)
    for a,b in product(q, repeat=2):
        if (a==b=="x" or {a,b} in ({"x","y"}, {"x","b"}, {"j","b"})):
            same(r.susceptibility(a,b), full.susceptibility(a,b))
        else:
            with pytest.raises(ValueError, match="not requested"):
                r.susceptibility(a,b)
    same(r.susceptibility(dict(x=1,y=-1), "x"),full.susceptibility(dict(x=1,y=-1), "x"))
    same(r.field_derivative("x", 2), full.field_derivative("x", 2))
    assert "selected susceptibilities: 4" in r.describe()


def test_mixing_full_and_selected_channels():
    m=glc.model()
    m.add_spin(.5, field=[1,2,3])
    c=glc.high_temperature(m,order=4)
    x,y,z = glc.cartesian_spins(prefix="").values()
    c.add_observable("x",x)
    c.add_expectation("z",z)
    c.add_observable("y",y)
    c.add_susceptibility("z","y")
    r=c.run()
    assert len(r["thermal_response"]["selected_susceptibilities"])==4
    same(r.susceptibility("y","x"), r.susceptibility("x","y"))
    with pytest.raises(ValueError, match="not requested"):
        r.susceptibility("x","z")
    # Lazy covariance is independent of the response selection.
    assert r.variance("z").order==4
    with pytest.raises(ValueError, match="duplicate"):
        c.add_susceptibility("y","z")


def test_one_selected_source_and_source_only_placements():
    m=glc.model()
    a=m.add_spin(.5)
    m.add_exchange(a,a,[1],1)
    probes=glc.cartesian_spins(prefix="")
    c=glc.high_temperature(m, order=6, symmetry=glc.has_spglib)
    c.add_expectation("x",probes["x"])
    means=c.run()
    assert means.expectation("x").coefficients==(0,)*6
    c.add_susceptibility("x")
    selected=c.run()
    assert means["cluster_count"] < selected["cluster_count"]
    full=glc.high_temperature(m, order=6)
    full.add_observable(probes)
    same(selected.susceptibility("x"),full.run().susceptibility("x"))


def test_multiple_bond_witnesses_and_missing_interaction():
    m=glc.model()
    i=m.add_spin(.5)
    a,b = [m.cell.bond(i,i,[d]) for d in (1,2)]
    m.add_exchange(a, J)
    m.add_exchange(b, 0)
    c=glc.high_temperature(m,order=5)
    c.add_expectation(dict(k=glc.bond_operator([a,b],B), u=glc.bond_operator(a,J)))
    fast=c.run()
    cfg=c.request()
    cfg["limits"] = dict(selection_rules=False, thermal_order_bound_zeros=False,
                         thermal_graphs=False,thermal_path_weights=False)
    slow=glc.run(cfg)
    for key in fast.series_names:
        same(fast.series(key),slow.series(key))
    assert fast["thermal_response"]["finite_traces"] < slow["thermal_response"]["finite_traces"]


def test_unregistered_and_invalid_pairs():
    m=glc.model()
    m.add_spin(.5)
    q=glc.spin([0,0,1])
    for c in (glc.high_temperature(m,order=4,field_order=4),
              glc.high_temperature(m,order=4,arithmetic="rational"),
              glc.high_field(m,order=4)):
        with pytest.raises(ValueError):
            c.add_expectation("q",q)
    c=glc.high_temperature(m,order=3)
    c.add_expectation({"x":q,"y":q})
    with pytest.raises(ValueError):
        c.add_susceptibility("x","typo")
    for invalid in (None, "xy", ["x"], [["x"]], [["x","typo"]], [["x","y"],["y","x"]]):
        cfg=c.request()
        cfg["susceptibilities"]=invalid
        with pytest.raises(ValueError):
            glc.run(cfg)


@pytest.mark.parametrize("reverse", [False, True])
def test_one_bad_partial_trace_disables_bond_pruning(reverse):
    # Sz tensor identity on a translated bond sums to the uniform on-site Sz.
    # The other source has two traceless legs and must not mask this term.
    bond = dict(kind="bond", bond_indices=[0])
    unit = dict(bond, name="single", matrices=[[
        [.5,0,0,0], [0,-.5,0,0], [0,0,.5,0], [0,0,0,-.5]]])
    sources = [dict(bond, name="exchange", tensor=J),unit]
    cfg = dict(model=dict(sites=[{}], bonds=[dict(a=0,b=0,delta=[1],J=J)]),
               expansion=dict(kind="high_temperature",order=5),
               observables=sources[::-1] if reverse else sources,
               susceptibilities=[["single","single"]])
    result = glc.run(cfg)
    reference = glc.run(dict(cfg, observables=[dict(kind="spin",name="single",direction=[0,0,1])]))
    same(result.susceptibility("single"), reference.susceptibility("single"))
    same(result.expectation("single"), reference.expectation("single"))


def test_unequal_spin_block_vs_independent_sites():
    m = glc.model(field=[.2,-.11,.31])
    a,b = m.add_spin(1), m.add_spin(.5,[.4])
    m.add_exchange(a,b,[0],J)
    c = glc.high_temperature(m, order=4)
    probes = glc.cartesian_spins(prefix="")
    c.add_expectation(probes)
    c.add_susceptibility("x","z")
    c.add_frequency_moments(probes,powers=[0,1,2,3])
    expected = c.run()
    block = glc.Block()
    i,j = block.add_spin(1), block.add_spin(.5,position=[.4])
    block.add_exchange(i,j,J=J)
    grouped = glc.Model(field=[.2,-.11,.31])
    grouped.add_site(block)
    cfg = c.request()
    cfg["model"] = grouped.request(kind="high_temperature",order=4)["model"]
    r = glc.run(cfg)
    same(r.susceptibility("x","z"), expected.susceptibility("x","z"))
    for name in probes:
        same(r.expectation(name), expected.expectation(name))
        for k in range(4):
            for q in ([0],[.32]):
                same(r.frequency_moment(name,k,"y",momentum=q),
                     expected.frequency_moment(name,k,"y",momentum=q))
