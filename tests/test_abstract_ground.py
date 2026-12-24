"""Force the graph route. Compare signed rows before any Fourier sums."""
import itertools
import math
import random

import glc
import pytest

GRAPH = "abstract_graphs"


def square(xy=False, layer=False, other=None):
    m = glc.model(glc.unit_cell([1, 0], [0, 1]))
    a, b = m.add_spin(.5, [0, 0]), m.add_spin(.5, [.5, .5])
    if layer:
        m.add_exchange(a, b, [0, 0], 1)
        for site in (a, b):
            for d in ([1, 0], [0, 1]):
                m.add_exchange(site, site, d, [[1,0,0],[0,1,0],[0,0,int(not xy)]])
        return glc.local_product, m, dict(blocks=[[a, b]])
    for d in ([0, 0], [-1, 0], [0, -1], [-1, -1]):
        m.add_exchange(a, b, d, [[1,0,0],[0,int(not xy),0],[0,0,1]])
    return glc.ising, m, dict(axes=[[0,0,1],[0,0,-1]])


def mixed(seed, spin=.5, ising=False):
    rng = random.Random(seed)
    m = glc.model(glc.unit_cell([1]), field=[.03, .07, 2.3])
    a, b = m.add_spin(spin, [0]), m.add_spin(.5, [.37])
    for i,j,d in ((a,b,0),(b,a,1),(a,a,1)):
        t = [[rng.uniform(-.17,.17) for _ in range(3)] for _ in range(3)]
        t[2][2] = -.3
        m.add_exchange(i,j,[d],t)
    if ising:
        return glc.ising, m, dict(axes=[[0,0,1],[0,0,1]])
    return glc.high_field, m, {}


def close(a, b):
    assert a == pytest.approx(b, rel=3e-11, abs=3e-12)


def table(a, b, order):
    for k in set(a) | set(b):
        z = [0j]*(order+1)
        close(a.get(k,z), b.get(k,z))


def compare(a,b):
    assert a["algorithm"] == GRAPH and a["abstract_graphs"]["topologies"]
    assert b["algorithm"] in ("sites","clusters","inverse_response",GRAPH)
    assert a["series"].keys() == b["series"].keys()
    for k in a["series"]:
        close(a.series(k).coefficients,b.series(k).coefficients)
    table(a.hopping,b.hopping,a.order)
    if "dynamics" in a:
        def rows(p):
            return {(x["a"],x["b"],tuple(x["delta"])):[complex(*z) for z in x["coefficients"]]
                    for x in p["transition_amplitudes"]}
        for x,y in zip(a["dynamics"]["probes"],b["dynamics"]["probes"],strict=True):
            table(rows(x),rows(y),a.order)
    if "static_structure" in a:
        def rows(r):
            return {(x["a"],x["b"],tuple(x["delta"])):[complex(*z) for z in x["coefficients"]]
                    for x in r["static_structure"]["covariance"]}
        table(rows(a),rows(b),a.order)
        for x,y in zip(a["static_structure"]["means"],b["static_structure"]["means"],strict=True):
            close([complex(*z) for z in x["coefficients"]],[complex(*z) for z in y["coefficients"]])


def run(spec,n,algo,threads=1,static=True,probe=True):
    make,m,kw = spec
    c = make(m,**kw,order=n,algorithm=algo)
    p = {"X":glc.spin([.2,.6,-.3],weights=[1,-1]),"Y":glc.spin("y")}
    if probe:
        c.add_dynamical_structure_factor(p)
    else:
        c.add_excitations()
    if static:
        c.add_static_structure_factor(p,momenta=[[.181]*m.cell.dimension])
        c.add_static_response(p["X"], wavevector=[.5]*m.cell.dimension)
    return c.run(threads=threads)


@pytest.mark.parametrize("ising,spin,seed", list(itertools.product([False,True],[.5,1],[874,695])))
def test_oriented(ising,spin,seed):
    spec = mixed(seed,spin,ising)
    n = 2 if ising else 3
    compare(run(spec,n,GRAPH),run(spec,n,"clusters"))


@pytest.mark.parametrize("xy,layer",list(itertools.product([False,True],repeat=2)))
def test_square(xy,layer):
    spec = square(xy,layer)
    n = 4 if layer else 2
    a = run(spec,n,GRAPH)
    compare(a,run(spec,n,"clusters"))
    compare(a,run(spec,n,GRAPH,2))
    assert a["abstract_graphs"]["embeddings"] > a["abstract_graphs"]["topologies"]
    if layer:
        assert a["abstract_graphs"] == dict(topologies=10,embeddings=91,subtractions=107)


@pytest.mark.parametrize("xy", [False,True])
def test_square_hopping(xy):
    spec = square(xy)
    compare(run(spec,6,GRAPH,2,False,False),run(spec,6,"sites",1,False,False))


@pytest.mark.parametrize("xy,q",list(itertools.product([False,True],[[.5,.5],[0,0],[.5,0]])))
def test_pole(xy,q):
    make,m,kw=square(xy,True)
    def pole(a):
        c=make(m,**kw,algorithm=a,order=6)
        c.add_static_response(glc.spin("x",weights=[1,-1]),wavevector=q,gap=True)
        return c.run()
    a,b=pole(GRAPH),pole("inverse_response")
    assert a["algorithm"]==GRAPH and a["abstract_graphs"]["embeddings"]>0
    for key in a["series"]:
        close(a.series(key).coefficients,b.series(key).coefficients)
    close(a.static_response().gap.coefficients,b.static_response().gap.coefficients)



@pytest.mark.parametrize("method", ["high_field", "local_product", "ising"])
@pytest.mark.parametrize("power", [0, 1])
def test_generic_wavevector_via_two_real_fields(method,power):
    # A cosine alone would be low by a factor of two. The cross terms
    # of the sine and cosine components also check both separation signs.
    def measurement(size, direction, algorithm, q=None):
        m=glc.model(glc.unit_cell([1]),field=[0,0,2])
        sites=[m.add_spin(.5,[i/size]) for i in range(size)]
        for i,site in enumerate(sites):
            m.add_exchange(site,sites[(i+1)%size],[int(i+1==size)],
                           [[.2,.04,.02],[-.07,.11,.05],[.02,-.06,-.3]])
        kw=dict(axes=[[0,0,1]]*size) if method=="ising" else {}
        c=getattr(glc,method)(m,**kw,order=4,algorithm=algorithm)
        weights=[direction(2*math.pi*i/3) for i in range(size)]
        c.add_static_response(glc.spin([.2,.7,.3],weights=weights),wavevector=q,a_power=power)
        return c.run()
    a=measurement(1,math.cos,GRAPH,[1/3])
    assert "translation_parity" not in a["static_response"]
    expected=[0]*5
    for f in (math.sin,math.cos):
        r=measurement(3,f,"clusters")
        for i,x in enumerate(r.static_response().susceptibility.coefficients):
            expected[i]+=x
    close(a.static_response().susceptibility.coefficients,expected)
    close(a.static_response().energy_derivative.coefficients,[0]*5)


@pytest.mark.parametrize("case",["levels","symmetry","limit","space","pair","quad","local_graphs"])
def test_no_substitution(case):
    make,m,kw = square(False,case=="local_graphs")
    if case=="limit":
        kw["limits"]=dict(max_clusters=1)
    if case=="space":
        kw["limits"]=dict(max_support_workspace_bytes=1)
    if case=="symmetry":
        kw["symmetry"]=True
    if case=="quad":
        kw["arithmetic"]="quad"
    if case=="local_graphs":
        kw["limits"]=dict(local_graphs=False)
    with pytest.raises((ValueError,RuntimeError),match="abstract_graphs|unsupported|incompatible|max_clusters|max_support|level|pair|site|symmetry|graphs"):
        c=make(m,**kw,order=3,algorithm=GRAPH)
        if case=="pair":
            c.add_two_particle()
            c.add_dynamical_structure_factor({"x": glc.spin("x")})
        if case=="levels":
            c.add_excitations(levels=[[2],[2]])
        c.run()


def test_pole_cyclic_induced_support(tmp_path):
    make,m,kw=square(False,True)
    def go(method,pruning):
        c=make(m,**kw,order=5,algorithm=method,limits={"selection_rules":pruning})
        c.add_static_response(glc.spin("z",weights=[1,-1]),wavevector=[.5,0],gap=True)
        return c.run()
    a=go(GRAPH,False)
    b=go("inverse_response",True)
    for key in a["series"]:
        close(a.series(key).coefficients,b.series(key).coefficients)
    path=tmp_path/"pole.json"
    a.save(path)
    close(glc.Result.load(path).static_response().gap.coefficients,b.static_response().gap.coefficients)


def _bond(m, edge=1):
    a, b = m.cell.sites
    return glc.bond_operator(m.cell.bond(b, a, [edge]),
                             [[.2, -.4, .1], [.18, .31, 0], [.11, -.03, -.3]])


def _pair_rows(r):
    pairs = r["two_particle"]
    types = [(x["a"], x["b"], tuple(x["relative"])) for x in pairs["pair_types"]]
    return {(types[x["row"]], types[x["column"]], tuple(x["displacement"])):
            [complex(*z) for z in x["coefficients"]] for x in pairs["interaction"]}


@pytest.mark.parametrize("kind", ["ising", "high_field", "local_product"])
@pytest.mark.parametrize("spin,seed", [(.5, 717), (.5, 85), (1, 296)])
def test_graph_pair_transfers(kind, spin, seed):
    _, m, kw = mixed(seed, spin, kind == "ising")
    if spin == 1 and kind == "local_product":
        # The second onsite spin-one level is degenerate with two first
        # levels. Local hard-core pairs may not project it away.
        for route in ("clusters",GRAPH):
            c=glc.local_product(m, order=2, algorithm=route)
            c.add_two_particle(levels=[[1],[1]])
            with pytest.raises(RuntimeError,match="resonance"):
                c.run()
        return
    def run_pair(route, workers):
        c = getattr(glc,kind)(m, order=2 if kind=="ising" else 3, algorithm=route, **kw)
        c.add_two_particle()
        c.add_observable("bond", _bond(m))
        return c.run(threads=workers)
    r = run_pair(GRAPH, 1)
    assert r["abstract_graphs"]["subtractions"]
    assert _pair_rows(r)
    for b in (run_pair("clusters", 1), run_pair(GRAPH, 2 if glc.has_openmp else 1)):
        compare(r,b)
        table(_pair_rows(r), _pair_rows(b), r.order)


@pytest.mark.parametrize("xy", [False, True])
def test_graph_multiflavor_pairs(xy):
    make,m,kw = square(xy, True)
    def calc(route):
        c = make(m, **kw, order=3, algorithm=route)
        c.add_two_particle()
        return c.run()
    a,b = calc(GRAPH),calc("clusters")
    compare(a,b)
    table(_pair_rows(a),_pair_rows(b),3)
    assert a["abstract_graphs"]["topologies"] < a["abstract_graphs"]["embeddings"]


@pytest.mark.parametrize("kind", ["ising", "high_field", "local_product"])
@pytest.mark.parametrize("seed", [39,141])
def test_marked_bond_and_contact(kind,seed):
    _,m,kw = mixed(seed,.5,kind=="ising")
    a = _bond(m)
    b = glc.spin([.23,-.3,.7])
    def calc(route,q):
        c = getattr(glc,kind)(m,**kw,order=2,algorithm=route)
        c.add_observable("edge",a)
        c.add_static_response(a,contact=b,wavevector=q,kind="derivative")
        return c.run()
    for q in ([0],[.5]):
        compare(calc(GRAPH,q),calc("clusters",q))
    q=[.153]
    c = getattr(glc,kind)(m,**kw,order=2,algorithm=GRAPH)
    c.add_static_structure_factor({"b":a,"s":b},momenta=[q])
    c.add_static_response(a,wavevector=q)
    r=c.run()
    from glc.experimental import frequency_moments
    other = "sites" if kind=="ising" else "clusters"
    ref=frequency_moments(getattr(glc,kind)(m,**kw,order=2,algorithm=other),
                          {"b":a,"s":b},powers=[-1,0])
    for i,j in itertools.product("bs",repeat=2):
        close(r.covariance(i,j,momentum=q).coefficients,
              ref.frequency_moment(i,0,j,momentum=q).coefficients)
    # A real static modulation averages the two momenta, including on
    # nonreciprocal Hamiltonians.
    want=[x+y for x,y in zip(*(ref.frequency_moment("b",-1,momentum=p).coefficients
                               for p in [q,[-q[0]]]))]
    close(r.static_response().susceptibility.coefficients,want)


@pytest.mark.parametrize("kind", ["ising","high_field","local_product"])
@pytest.mark.parametrize("seed,spin", [(61,.5),(85,1)])
def test_graph_moments(kind,seed,spin):
    _,m,kw=mixed(seed,spin,kind=="ising")
    from glc.experimental import frequency_moments
    def go(route,t):
        c=getattr(glc,kind)(m,**kw,order=3,algorithm=route)
        return frequency_moments(c,{"b":_bond(m),"s":glc.spin([.23,.1,-.7])},
                                 powers=range(-3,5),threads=t)
    a=go(GRAPH,2 if glc.has_openmp else 1)
    assert a["algorithm"]==GRAPH and a["abstract_graphs"]["subtractions"]
    def rows(r,p):
        return {(x["a"],x["b"],tuple(x["delta"])):[complex(*z) for z in x["coefficients"]]
                for x in r["ground_frequency_moments"]["moments"][str(p)]}
    for b in [go("sites" if kind=="ising" else "clusters",1),go(GRAPH,1)]:
        for p in a.powers:
            table(rows(a,p),rows(b,p),3)


def test_pair_resource_limit_and_bare_resonance():
    make,m,kw=mixed(143)
    c=make(m,**kw,order=2,algorithm=GRAPH,limits=dict(max_pair_workspace_bytes=1))
    c.add_two_particle()
    with pytest.raises((ValueError, RuntimeError),match="max_pair_workspace_bytes"):
        c.run()
    make,m,kw=square(True)
    c=make(m,**kw,order=3,algorithm=GRAPH)
    c.add_two_particle()
    with pytest.raises(RuntimeError, match="resonance"):
        c.run()


@pytest.mark.parametrize("kind", ["ising","high_field","local_product"])
@pytest.mark.parametrize("seed", [764,107])
def test_bond_transition_phases(kind,seed):
    _,m,kw=mixed(seed,.5,kind=="ising")
    def run_with(route):
        c=getattr(glc,kind)(m,**kw,order=2,algorithm=route)
        c.add_dynamical_structure_factor({"b":_bond(m),"s":glc.spin([.23,.1,-.7])})
        return c.run()
    r=run_with(GRAPH)
    b=run_with("clusters")
    compare(r,b)
    for x,y in zip(r["dynamics"]["probes"],b["dynamics"]["probes"],strict=True):
        assert x.get("positions")==y.get("positions")


@pytest.mark.parametrize("kind", ["high_field", "local_product", "ising"])
@pytest.mark.parametrize("q", [[0], [.5], [.213], [-.787], [1]])
@pytest.mark.parametrize("bond", [False, True])
def test_response_methods(kind, q, bond, tmp_path):
    # Broken reflection, complex matrix elements and a bond crossing cells
    # distinguish the anchor from the physical position and q from -q.
    _, m, kw = mixed(812, 1 if bond else .5, kind == "ising")
    spin = glc.spin([.3, .7, -.4], weights=[.25, -1])
    a, b = (_bond(m), spin) if bond else (spin, _bond(m))

    def run(method, threads):
        c = getattr(glc, kind)(m, **kw, order=3, algorithm=GRAPH)
        c.add_static_response(a, method=method, wavevector=q, kind="twist",
                              contact=b, a_power=int(not bond), b_power=int(bond))
        c.add_static_structure_factor({"a": a, "b": b}, momenta=[q])
        r = c.run(threads=threads)
        info = r["static_calculation"]
        assert info["method"] == ("direct" if method == "direct" else "inverse_moment")
        assert info["finite_solves"] and info["embeddings"]
        assert r["input"]["static_response"].get("method", "auto") == method
        return r

    direct = run("direct", 1)
    inverse = run("inverse_moment", 1)
    compare(inverse, direct)
    auto = run("auto", 2 if glc.has_openmp else 1)
    compare(auto, inverse)
    path = tmp_path / "response.json"
    auto.save(path)
    restored = glc.Result.load(path)
    assert restored["static_calculation"]["method"] == "inverse_moment"
    compare(restored, direct)


@pytest.mark.parametrize("n", [0, 1, 2])
@pytest.mark.parametrize("q", [[0], [.293]])
def test_shifted_response_boundary(n, q):
    # A single polarized spin has <Sz>=1/2 and transverse chi=1/(2h).
    m = glc.model(field=[0, 0, 2])
    m.add_spin(.5)
    for method in ("auto", "direct", "inverse_moment"):
        c = glc.high_field(m, order=n, algorithm=GRAPH)
        c.add_static_response(glc.spin([1, 0, 1]), a_power=1, method=method, wavevector=q)
        r = c.run().static_response()
        close(r.energy_derivative.coefficients, [0, 0 if q[0] else .5, 0][:n+1])
        close(r.susceptibility.coefficients, [0, 0, .25][:n+1])


def test_response_selection_and_resource_guards():
    make, m, kw = square(False, True)
    x = glc.spin("x", weights=[1, -1])
    for route, op, options, method in (
            (GRAPH, x, {}, "typo"), (GRAPH, x, {}, None),
            ("clusters", x, {}, "inverse_moment"), (GRAPH, None, dict(contact=x), "inverse_moment"),
            (GRAPH, x, dict(gap=True), "direct"), ("inverse_response", x, {}, "inverse_moment")):
        c = make(m, **kw, order=2, algorithm=route)
        with pytest.raises(ValueError, match="method|inverse_moment"):
            c.add_static_response(op, method=method, **options)
        c.add_static_response(op, **options)
        cfg = c.request()
        cfg["static_response"]["method"] = method
        with pytest.raises(ValueError, match="method|inverse_moment"):
            glc.run(cfg)
    c = make(m, **kw, order=2, algorithm=GRAPH)
    c.add_static_response(contact=x)
    assert c.run()["static_calculation"]["method"] == "direct"
    for method in ("auto", "inverse_moment"):
        c = make(m, **kw, order=2, algorithm=GRAPH, limits=dict(max_local_workspace_bytes=1))
        c.add_static_response(x, method=method)
        with pytest.raises((ValueError, RuntimeError), match="workspace"):
            c.run()


def _solve_pair(make, m, kw, order, reduced, workers=1, **limits):
    algorithm = GRAPH if reduced is not None else "clusters"
    if reduced is not None:
        limits["pair_reduction"] = reduced
    c = make(m, **kw, order=order, algorithm=algorithm, limits=limits)
    c.add_two_particle()
    result = c.run(threads=workers)
    assert ("reduction" in result["two_particle"]) == bool(reduced)
    return result


def _all_pairs(a, b):
    compare(a, b)
    table(_pair_rows(a), _pair_rows(b), a.order)


@pytest.mark.parametrize("xy", [False, True])
def test_pair_orbits_and_folds(xy):
    make, m, kw = square(xy, True)
    # All three triplet flavours, oriented transfers around a square and
    # subgraphs with more than one injection into the same parent.
    args = make, m, kw, 4
    a = _solve_pair(*args, True, wave_storage="sparse")
    info = a["two_particle"]["reduction"]
    assert info["excluded_position_pairs"] > 0
    assert info["expanded_rows"] > 2*info["representatives"] > 0
    assert info["skipped_columns"] > 0
    assert not info["linear"]
    _all_pairs(a, _solve_pair(*args, False))
    _all_pairs(a, _solve_pair(*args, None))
    dense = _solve_pair(*args, True, 2 if glc.has_openmp else 1, wave_storage="dense")
    _all_pairs(a, dense)
    rows = _pair_rows(a)
    for (left, right, d), row in rows.items():
        close(row, [v.conjugate() for v in rows[right, left, tuple(-x for x in d)]])


@pytest.mark.parametrize("seed", [314, 187, 241, 777])
@pytest.mark.parametrize("kind", ["high_field", "local_product"])
def test_complex_pair_images_and_broken_parity(kind, seed):
    # Nonuniform gaps exercise the final commutator in the PCAT gauge.
    rng = random.Random(seed)
    m = glc.model(glc.unit_cell([1]))
    a = m.add_spin(.5, field=[0, 0, 2.0])
    b = m.add_spin(.5, [.4], field=[0, 0, 2.31])
    for x, y, d in ((a, b, 0), (b, a, 1), (a, a, 1)):
        j = [[rng.uniform(-.3, .3) for _ in range(3)] for _ in range(3)]
        if seed % 2 == 0:
            j[0][2] = j[2][0] = j[1][2] = j[2][1] = 0
        m.add_exchange(x, y, [d], j)
    args = getattr(glc, kind), m, {}, 4
    a = _solve_pair(*args, True)
    assert any(abs(z.imag) > 1e-8 for row in _pair_rows(a).values() for z in row)
    _all_pairs(a, _solve_pair(*args, False))
    _all_pairs(a, _solve_pair(*args, None))
    if glc.has_openmp:
        b = _solve_pair(*args, True, 2, worker_batch_size=3)
        assert _pair_rows(a) == _pair_rows(b)


@pytest.mark.parametrize("make", [glc.high_field, glc.local_product])
def test_pair_exact_sector_closure(make):
    def chain(change):
        m = glc.model(field=[0, 0, 2])
        a = m.add_spin(.5)
        m.add_exchange(a, a, [1], [[1, .3, 0], [-.3, 1+change, 0], [0, 0, .7]])
        return m
    m = chain(0)
    a = _solve_pair(make, m, {}, 5, True)
    assert a["two_particle"]["reduction"]["linear"]
    assert a["abstract_graphs"]["topologies"] == 2
    _all_pairs(a, _solve_pair(make, m, {}, 5, False))
    for row in _pair_rows(a).values():
        assert not any(row[2:])
    # A weak pair-creation amplitude must invalidate exact closure.
    m = chain(2**-42)
    b = _solve_pair(make, m, {}, 5, True)
    assert not b["two_particle"]["reduction"]["linear"]
    _all_pairs(b, _solve_pair(make, m, {}, 5, False))


@pytest.mark.parametrize("kind", ["high_field", "ising"])
def test_pair_reduction_grade_limits(kind):
    _, m, kw = mixed(162, 1, ising=kind == "ising")
    args = getattr(glc, kind), m, kw, 2
    a = _solve_pair(*args, True)
    info = a["two_particle"]["reduction"]
    assert not info["linear"] and not info["screened_graphs"]
    _all_pairs(a, _solve_pair(*args, False))


@pytest.mark.parametrize("make", [glc.high_field, glc.local_product])
def test_pair_reduction_guard(make):
    _, m, kw = mixed(27)
    for algorithm, pairs in (("clusters", True), (GRAPH, False)):
        c = make(m, **kw, order=2, algorithm=algorithm, limits=dict(pair_reduction=True))
        if pairs:
            c.add_two_particle()
        with pytest.raises(ValueError, match="pair_reduction"):
            c.run()


def test_pair_zero_support_and_order_prefix():
    # At six insertions the endpoint test can exclude a whole tree.
    # Four external legs must touch all leaves and supply the correct parity.
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, 2])
    a = m.add_spin(.5)
    for d in ([1, 0], [0, 1]):
        m.add_exchange(a, a, d, [[1, 0, 0], [0, 0, 0], [0, 0, 1]])
    args = glc.high_field, m, {}, 6
    r = _solve_pair(*args, True)
    info = r["two_particle"]["reduction"]
    assert info["zero_graphs"] > 0
    assert info["wave_solves"] + info["zero_graphs"] == r["cluster_count"]
    _all_pairs(r, _solve_pair(*args, False))
    prefix = _solve_pair(glc.high_field, m, {}, 5, True)
    table({k: v[:6] for k, v in _pair_rows(r).items()}, _pair_rows(prefix), 5)
    table({k: v[:6] for k, v in r.hopping.items()}, prefix.hopping, 5)
    close(r.energy.coefficients[:6], prefix.energy.coefficients)


def test_pair_column_budget_and_explicit_reference():
    make, m, kw = square(False, True)
    for reduce in (False, True):
        with pytest.raises((RuntimeError, ValueError), match="workspace"):
            _solve_pair(make, m, kw, 4, reduce, wave_storage="sparse",
                        max_local_workspace_bytes=1)
