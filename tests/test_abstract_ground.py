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
        if case=="symmetry":
            c.add_dynamical_structure_factor({"x": glc.spin("x")})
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


def _assisted_ring(seed, *, n=6, reverse=False, extra=None, onsite=None):
    """An occupied level creates or removes its neighbour. Include complex flips."""
    rng = random.Random(seed)
    m = glc.model()
    ops = {"N": [[0, 0], [0, 1]], "X": [[0, 1], [1, 0]],
           "Y": [[0, -1j], [1j, 0]], "I": [[1, 0], [0, 1]]}
    sites = [m.add_local([[0, 0], [0, 1]], ops, position=[i/n], v=onsite if i == 0 else None)
             for i in range(n)]
    for i in range(n):
        a, b = sites[i], sites[(i+1) % n]
        if reverse and i % 2:
            a, b = b, a
        m.add_product(a, "N", b, "X", [0], rng.uniform(.11, .21))
        m.add_product(b, "Y", a, "N", [0], rng.uniform(-.1, .1))
        m.add_product(a, "N", b, "N", [0], rng.uniform(-.1, .1))
    if extra:
        m.add_product(sites[0], extra[0], sites[1], extra[1], [0], extra[2])
    return m


def _occupation(m, order, pairs, mode=None, *, algorithm=GRAPH, threads=1, blocks=None,
                levels=None, **limits):
    if mode is not None:
        limits["occupation_bound"] = mode
    c = glc.local_product(m, blocks=blocks, order=order, algorithm=algorithm, limits=limits)
    (c.add_two_particle if pairs else c.add_excitations)(levels=levels)
    return c.run(threads=threads)


@pytest.mark.parametrize("pairs", [False, True])
@pytest.mark.parametrize("order,seed,reverse", [(4, 38, True), (5, 91, False), (7, 2, True)])
def test_occupation_matrix_and_reachability(order, seed, reverse, pairs):
    m = _assisted_ring(seed, reverse=reverse)
    run = lambda *a, **kw: _occupation(m, order, pairs, *a, **kw)
    fast = run()
    info = fast["occupation_bound"]
    assert info["applied"] and info["max_vertices"] == order//2 + 1 + pairs
    if reverse and (order == 7 or not pairs):
        assert info["skipped_graphs"] > 0
    slow = run(False)
    assert not slow["occupation_bound"]["applied"]
    assert fast["cluster_count"] < slow["cluster_count"]
    same = _all_pairs if pairs else compare
    same(fast, slow)
    regular = run(algorithm="clusters")
    assert regular["algorithm"] == "clusters"
    assert regular["occupation_bound"]["applied"]
    assert regular["occupation_bound"]["max_vertices"] == info["max_vertices"]
    if reverse and (order == 7 or not pairs):
        assert regular["occupation_bound"]["skipped_graphs"] > 0
    unbounded = run(False, algorithm="clusters")
    assert not unbounded["occupation_bound"]["applied"]
    assert regular["cluster_count"] < unbounded["cluster_count"]
    same(fast, regular)
    same(fast, unbounded)
    same(fast, run(True, algorithm="clusters", local_graphs=False, wave_storage="dense"))
    same(fast, run("auto", algorithm="clusters", wave_storage="sparse",
                   threads=2 if glc.has_openmp else 1, worker_batch_size=3))
    same(fast, run(True, wave_storage="dense", kernel_cache_bytes=0))
    same(fast, run("auto", wave_storage="sparse", threads=2 if glc.has_openmp else 1,
                   worker_batch_size=3))
    if pairs:
        ref = run(pair_reduction=False)
        assert not ref["occupation_bound"]["applied"]
        same(fast, ref)


@pytest.mark.parametrize("field,reverse", [(0., False), (.25, True)])
@pytest.mark.parametrize("pairs", [False, True])
def test_occupation_dimer_all_virtual_flavours(field, reverse, pairs):
    def dimer(change):
        m = glc.model(field=[0, 0, field])
        a, b = m.add_spin(.5), m.add_spin(.5, [.4])
        m.add_exchange(a, b, [0], 1)
        m.add_exchange(a, a, [1], 1)
        # Opposite input orientation on the second contact.
        m.add_exchange(a, b, [-1], 1+change)
        return m, [[b, a] if reverse else [a, b]]

    m, blocks = dimer(0.)
    args = m, 4, pairs
    r = _occupation(*args, True, blocks=blocks)
    assert r["occupation_bound"]["applied"]
    assert len(r["excitation_flavors"]) == (1 if field else 3)
    same = _all_pairs if pairs else compare
    same(r, _occupation(*args, False, blocks=blocks))
    same(r, _occupation(*args, True, algorithm="clusters", blocks=blocks))
    same(r, _occupation(*args, False, algorithm="clusters", blocks=blocks))
    bad, blocks = dimer(2**-49)
    for algorithm in (GRAPH, "clusters"):
        fallback = _occupation(bad, 3, pairs, blocks=blocks, algorithm=algorithm)
        assert not fallback["occupation_bound"]["applied"]
        with pytest.raises(ValueError, match="occupation_bound"):
            _occupation(bad, 3, pairs, True, blocks=blocks, algorithm=algorithm)


@pytest.mark.parametrize("extra", [("I", "N", .3), ("X", "X", 2**-80), ("Y", "X", .07)])
def test_occupation_guard(extra):
    m = _assisted_ring(17, extra=extra)
    auto = _occupation(m, 4, True)
    assert not auto["occupation_bound"]["applied"]
    _all_pairs(auto, _occupation(m, 4, True, False))
    fallback = _occupation(m, 4, True, algorithm="clusters")
    assert not fallback["occupation_bound"]["applied"]
    _all_pairs(auto, fallback)
    with pytest.raises(ValueError, match="occupation_bound"):
        _occupation(m, 4, True, True, algorithm="clusters")
    with pytest.raises(ValueError, match="occupation_bound"):
        _occupation(m, 4, True, True)


def test_occupation_force_and_budget():
    m = _assisted_ring(71)
    r = _occupation(m, 4, False, True)
    limit = r["cluster_count"]
    compare(r, _occupation(m, 4, False, max_clusters=limit))
    with pytest.raises((ValueError, RuntimeError), match="max_clusters"):
        _occupation(m, 4, False, False, max_clusters=limit)
    with pytest.raises((ValueError, RuntimeError), match="max_clusters"):
        _occupation(m, 4, False, True, max_clusters=limit-1)
    for kw in (dict(reference_certificate=False), dict(selection_rules=False),
               dict(pair_reduction=False), dict(max_support_workspace_bytes=1024)):
        with pytest.raises(ValueError, match="occupation_bound"):
            _occupation(m, 4, True, True, **kw)
    for invalid in ("on", 1, "true"):
        with pytest.raises(ValueError, match="occupation_bound"):
            _occupation(m, 3, False, invalid)


@pytest.mark.parametrize("pairs", [False, True])
def test_occupation_with_onsite_seed(pairs):
    m = _assisted_ring(4, reverse=True, onsite=[[.125, .01], [.01, 0]])
    fast = _occupation(m, 5, pairs, True)
    same = _all_pairs if pairs else compare
    same(fast, _occupation(m, 5, pairs, False))
    same(fast, _occupation(m, 5, pairs, True, algorithm="clusters"))
    same(fast, _occupation(m, 5, pairs, False, algorithm="clusters"))


@pytest.mark.parametrize("algorithm", [GRAPH, "clusters"])
def test_occupation_resonance_and_unretained_levels(algorithm):
    # The excluded second local excitation resonates with a pair. Retaining
    # only the first level must never turn the denominator check off.
    m = glc.model()
    a = m.add_local([[0,0,0], [0,1,0], [0,0,2]],
                    {"X": [[0,1,0], [1,0,0], [0,0,0]],
                     "T": [[0,0,0], [0,0,1], [0,1,0]]})
    m.add_product(a, "X", a, "T", [1])
    with pytest.raises(ValueError, match="occupation_bound.*separation"):
        _occupation(m, 4, True, True, algorithm=algorithm)
    for mode in ("auto", False):
        with pytest.raises((RuntimeError, ValueError), match="resonan"):
            _occupation(m, 4, True, mode, algorithm=algorithm)


def test_occupation_rejects_exchange_without_pair_creation():
    # XX + YY annihilates two vacua but moves an excitation in one step.
    m = glc.model()
    a = m.add_local([[0, 0], [0, 1]], {"X": [[0, 1], [1, 0]], "Y": [[0, -1j], [1j, 0]]})
    for axis in "XY":
        m.add_product(a, axis, a, axis, [1])
    with pytest.raises(ValueError, match="occupation_bound"):
        _occupation(m, 5, False, True)
    fallback = _occupation(m, 5, False)
    assert not fallback["occupation_bound"]["applied"]
    regular = _occupation(m, 5, False, algorithm="clusters")
    assert not regular["occupation_bound"]["applied"]
    compare(fallback, regular)
    with pytest.raises(ValueError, match="occupation_bound"):
        _occupation(m, 5, False, True, algorithm="clusters")


@pytest.mark.parametrize("algorithm", [GRAPH, "clusters"])
def test_occupation_probes_and_unexcited_requests(algorithm):
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], 1)
    m.add_exchange(a, a, [1], 1)
    m.add_exchange(b, a, [1], 1)
    for probe in (False, True):
        c = glc.local_product(m, order=3, blocks=[[a, b]], algorithm=algorithm,
                              limits={"occupation_bound": True})
        if probe:
            c.add_excitations()
            c.add_dynamical_structure_factor({"z": glc.spin("z", weights=[1, -1])})
        with pytest.raises(ValueError, match="occupation_bound"):
            c.run()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("algorithm", [GRAPH, "clusters"])
def test_occupation_ed_both_bands(reverse, algorithm):
    ed = pytest.importorskip("glc_ed")
    np = pytest.importorskip("numpy")
    # Independent 16-state Hamiltonian. GLC-ED extracts the mean energy
    # of each entire multiplet by direct diagonalization on two contours.
    count, order = 4, 6
    m = _assisted_ring(281, n=count, reverse=reverse)
    req = glc.local_product(m, order=order).request()["model"]
    def lift(i, op):
        return np.kron(np.eye(2**i), np.kron(op, np.eye(2**(count-1-i))))
    ops = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
           "N": np.diag([0, 1])}
    h0 = sum(lift(i, ops["N"]) for i in range(count))
    v = np.zeros_like(h0, dtype=complex)
    for item in req["products"]:
        c = item["coefficient"]
        value = complex(*c) if isinstance(c, (tuple, list)) else c
        v += value*lift(item["a"], ops[item["left"]]) @ lift(item["b"], ops[item["right"]])
    one, two = [_occupation(m, order, pairs, True, algorithm=algorithm) for pairs in (False, True)]
    table(one.hopping, two.hopping, order)
    h = sum(np.asarray(v) for (i, j, _), v in one.hopping.items() if i == j)/count
    w = sum(np.asarray(v) for (i, j, _), v in _pair_rows(two).items() if i == j)
    for level, actual in ((ed.level(1, count), h),
                          (ed.level(count+1, math.comb(count, 2)), 2*h+w/math.comb(count, 2))):
        expected = ed.series(h0, h0+v, order, excited=level).require()["gap"]
        assert np.max(abs(expected[2:])) > 1e-5
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("algorithm", [GRAPH, "clusters"])
def test_occupation_pre_rotation_cancellation(algorithm):
    def tilted(eps):
        m = glc.model()
        # The vacuum is proportional to (1,-1). Its expectation of S is
        # -eps, even when rounding in the basis change gives exactly zero.
        a = m.add_local([[1, 1], [1, 1]], {"T": [[1, 1], [1, 1]],
                                           "S": [[1, eps], [eps, -1]]})
        m.add_product(a, "T", a, "S", [1])
        return m
    assert _occupation(tilted(0), 5, True, True, algorithm=algorithm)["occupation_bound"]["applied"]
    weak = tilted(2**-100)
    assert not _occupation(weak, 5, True, algorithm=algorithm)["occupation_bound"]["applied"]
    with pytest.raises(ValueError, match="occupation_bound"):
        _occupation(weak, 5, True, True, algorithm=algorithm)


@pytest.mark.parametrize("pairs,order,expected", [(False, 4, -2), (True, 3, .375)])
def test_occupation_closed_loop_weight(pairs, order, expected):
    # Three interactions on three vertices. The two inward arrows alone
    # cannot spread from a single seed, but the completed triangle can.
    linked = 0
    zero = (0, 0, 0)
    for mask in range(1, 8):
        m = glc.model()
        ops = {"N": [[0, 0], [0, 1]], "F": [[0, 1], [1, .25]]}
        s = [m.add_local([[0, 0], [0, 1]], ops, position=[i/3]) for i in range(3)]
        for i, (a, b) in enumerate([(0, 1), (0, 2), (2, 1)]):
            if mask & (1 << i):
                m.add_product(s[a], "N", s[b], "F", [0])
        r = _occupation(m, order, pairs, True, algorithm="clusters")
        assert r["occupation_bound"]["max_vertices"] == 3
        assert r["max_support_order"] == order
        if pairs:
            row = _pair_rows(r).get(((0, 1, zero), (0, 2, zero), zero))
        else:
            row = r.hopping[0, 0, zero]
        if row is not None:
            linked += (-1)**(3-mask.bit_count()) * row[order]
    assert linked == pytest.approx(expected, abs=1e-13, rel=0)


@pytest.mark.parametrize("pairs", [False, True])
def test_occupation_cluster_growth_limit(pairs):
    # All translated copies have the same basis index. Reject a new
    # translation before charging it to the cluster budget.
    m = glc.model()
    a = m.add_local([[0, 0], [0, 1]], {"N": [[0, 0], [0, 1]], "F": [[0, 1], [1, .2]]})
    m.add_product(a, "N", a, "F", [1])
    # At first order the single sector is empty of interaction
    # clusters, while a pair already feels the diagonal coupling.
    one = _occupation(m, 1, pairs, True, algorithm="clusters")
    assert one["cluster_count"] == int(pairs)
    assert one.hopping[0, 0, (0, 0, 0)] == (1, 0)
    if pairs:
        assert list(_pair_rows(one).values()) == [[0, .2]]
    limit = 3 + int(pairs)
    kw = dict(algorithm="clusters", max_clusters=limit)
    r = _occupation(m, 6, pairs, True, **kw)
    assert r["cluster_count"] == limit
    assert r["occupation_bound"]["max_vertices"] == limit + 1
    assert r["occupation_bound"]["rejected_extensions"] > 0
    with pytest.raises((ValueError, RuntimeError), match="max_clusters"):
        _occupation(m, 6, pairs, False, **kw)
    with pytest.raises((ValueError, RuntimeError), match="max_clusters"):
        _occupation(m, 6, pairs, True, algorithm="clusters", max_clusters=limit-1)
    for off in (dict(selection_rules=False), dict(reference_certificate=False),
                dict(max_support_workspace_bytes=1024)):
        with pytest.raises(ValueError, match="occupation_bound"):
            _occupation(m, 6, pairs, True, algorithm="clusters", **off)


@pytest.mark.parametrize("pairs", [False, True])
@pytest.mark.skipif(not glc.has_spglib, reason="requires spatial symmetry search")
def test_occupation_clusters_symmetry(pairs):
    m = glc.model(glc.unit_cell([1, 0], [0, 1]))
    a = m.add_local([[0, 0], [0, 1]], {"N": [[0, 0], [0, 1]], "X": [[0, 1], [1, 0]]},
                    position=[0, 0], physical_spins=1)
    for d in ([0, 1], [1, 0]):
        for k, v in [("N", "X"), ("X", "N")]:
            m.add_product(a, k, a, v, d, .25)
    c = glc.local_product(m, order=4, symmetry=True)
    (c.add_two_particle if pairs else c.add_excitations)()
    r = c.run(threads=2 if glc.has_openmp else 1)
    assert r["algorithm"] == "clusters" and r["occupation_bound"]["applied"]
    assert r["symmetry"]["clusters_reused"] > 0
    same = _all_pairs if pairs else compare
    graph = _occupation(m, 4, pairs, True)
    same(graph, r)
    same(graph, _occupation(m, 4, pairs, False, algorithm="clusters"))


def test_occupation_default_preserves_marked_request():
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], 1)
    m.add_exchange(a, a, [1], .25)
    m.add_exchange(b, a, [1], .25)

    def run(**options):
        c = glc.local_product(m, order=3, blocks=[[a, b]], **options)
        c.add_excitations()
        c.add_dynamical_structure_factor({"z": glc.spin("z", weights=[1, -1])})
        return c.run(threads=1)
    r = run()
    assert not r["occupation_bound"]["applied"]
    assert "unmarked" in r["occupation_bound"]["reason"]
    compare(run(algorithm=GRAPH, limits={"occupation_bound": False}), r)


@pytest.mark.parametrize("pairs", [False, True])
@pytest.mark.parametrize("arithmetic", ["floating", "quad"] if glc.has_quad else ["floating"])
def test_occupation_ordinary_full_basis(pairs, arithmetic):
    m = _assisted_ring(4, n=5, reverse=True)
    graph = _occupation(m, 5, pairs, False)
    check = _all_pairs if pairs else compare
    for mode in (True, False):
        c = glc.local_product(m, order=5, arithmetic=arithmetic,
                              limits=dict(occupation_bound=mode, compact_states=False,
                                          local_graphs=False, split_components=False))
        (c.add_two_particle if pairs else c.add_excitations)()
        r = c.run(threads=1)
        assert r["algorithm"] == "clusters" and r["occupation_bound"]["applied"] == mode
        assert r["full_solves"] and r["compact_solves"] == 0
        check(graph, r)


def _branches(spin=.5, *, distinct=False, cycle=False, broken=False):
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, 3])
    a = m.add_spin(.5, [0, 0])
    b = m.add_spin(spin, [.31, .27])
    for i, d in enumerate(([0, 0], [1, 0], [0, 1])):
        k = .125 * (1 + i if distinct else 1)
        m.add_exchange(a, b, d, [[.5, k, 0], [k, -.5, 0], [0, 0, -.5]])
    if cycle or broken:
        m.add_exchange(a, a, [1, 0], [[.5, 0, 0], [0, .5 if broken else -.5, 0], [0, 0, -.5]])
    return m


def _induced(m, algorithm=None, *, order=8, threads=1, symmetry=False, mean=False,
             energy=False, **limits):
    c = glc.ising(m, axes=[[0, 0, 1]] * len(m.cell.sites), order=order, algorithm=algorithm,
                  symmetry=symmetry, limits=limits)
    if mean:
        c.add_observable("staggered", glc.spin("z", weights=[1, -.25]))
    if not energy:
        c.add_excitations()
    return c.run(threads=threads)


@pytest.mark.parametrize("spin,mean,energy", [(.5, False, False), (1, True, False),
                                             (1.5, False, True)])
def test_automatic_induced_branching(spin, mean, energy):
    m = _branches(spin)
    options = dict(mean=mean, energy=energy)
    a = _induced(m, **options)
    assert "algorithm" not in a["input"]["expansion"]
    stats = a["induced_kernels"]
    assert stats["deletion_maps"] and stats["composed_parents"] and stats["compact_operators"]
    if spin == .5:
        assert stats["packed_sectors"] and stats["metric_orders_saved"] and stats["omitted_sectors"]
    control = _induced(m, GRAPH, induced_optimizations=False, **options)
    assert not any(control["induced_kernels"].values())
    assert a["abstract_graphs"] == control["abstract_graphs"]
    compare(a, control)
    sites = _induced(m, "sites", **options)
    assert sites["algorithm"] == "sites"
    compare(a, sites)
    if glc.has_openmp:
        parallel = _induced(m, threads=3, **options)
        assert parallel["induced_kernels"]["parallel_placements"]
        assert parallel["induced_kernels"]["parallel_parents"]
        assert parallel["series"] == a["series"]
        assert parallel.hopping == a.hopping
        compare(a, _induced(m, threads=2, worker_batch_size=1, parallel_enumeration=False, **options))


@pytest.mark.parametrize("cycle,broken", [(True, False), (False, True)])
def test_induced_guard_on_odd_cycle_or_mixed_steps(cycle, broken):
    m = _branches(cycle=cycle, broken=broken)
    a = _induced(m, GRAPH, order=6)
    assert a["induced_kernels"]["omitted_sectors"] == 0
    compare(a, _induced(m, GRAPH, order=6, induced_optimizations=False))
    compare(a, _induced(m, "sites", order=6, compact_states=False))


def test_induced_dispatch_boundaries():
    m = _branches()
    compare(_induced(m, order=6), _induced(m, "sites", order=6))
    for options in [dict(order=5), dict(energy=True, mean=True), dict(induced_optimizations=False),
                    dict(max_support_workspace_bytes=(64 << 20)-1)]:
        assert _induced(m, **options)["algorithm"] == "sites"
    assert _induced(_branches(distinct=True))["algorithm"] == "sites"
    with pytest.raises((ValueError, RuntimeError), match="max_clusters"):
        _induced(m, max_clusters=5)


@pytest.mark.skipif(not glc.has_spglib, reason="requires spglib")
def test_induced_transport_preserves_directed_hopping():
    cell = glc.unit_cell([1, 0], [0, 1])
    m = glc.model(cell)
    a = m.add_spin(.5, [0, 0])
    for d in ([1, 0], [0, 1]):
        m.add_exchange(a, a, d, [[1, .25, 0], [.25, -1, 0], [0, 0, -1]])
    r = _induced(m, symmetry=True)
    assert r["symmetry"]["verified_operations"] > 1
    assert r["symmetry"]["clusters_reused"] > 0
    ref = _induced(m, GRAPH, symmetry=False, induced_optimizations=False)
    assert r["abstract_graphs"] == ref["abstract_graphs"]
    compare(r, ref)
    compare(r, _induced(m, GRAPH, symmetry=True, site_orbits=False))
    compare(_induced(m, GRAPH, symmetry=True, energy=True),
            _induced(m, "sites", energy=True))


@pytest.mark.parametrize("spin,mean", [(.5, False), (1., True)])
def test_automatic_real_wave_kernels(spin, mean):
    # Nonuniform cells exercise compact labels with and without the product
    # reordering needed by diagonal observables.
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, 3])
    a, b = m.add_spin(.5), m.add_spin(spin, [.28, .39])
    for delta in ([0, 0], [0, 1], [-1, 0]):
        m.add_exchange(a, b, delta, [[.375, 0, 0], [0, -.375, 0], [0, 0, -.25]])
    ref = _induced(m, GRAPH, mean=mean, induced_optimizations=False)
    assert not any(ref["induced_kernels"].values())
    for route in (None, GRAPH, "sites"):
        r = _induced(m, route, mean=mean)
        assert r["algorithm"] == (route or GRAPH)
        if route is None:
            auto = r
        stats = r["induced_kernels"]
        assert stats["tiled_sectors"] and stats["gathered_sectors"]
        assert stats["indexed_operators"] and stats["reused_components"]
        compare(ref, r)
    if glc.has_openmp:
        other = _induced(m, mean=mean, threads=3)
        assert other["series"] == auto["series"]
        assert other.hopping == auto.hopping


def test_wave_dispatch_guards_and_complex_fallback():
    m = _branches()
    ref = _induced(m, GRAPH)
    assert ref["induced_kernels"]["packed_sectors"]
    assert not ref["induced_kernels"]["gathered_sectors"]
    assert not ref["induced_kernels"]["tiled_sectors"]
    for args in (dict(sector_blocks=False), dict(compact_states=False)):
        control = _induced(m, GRAPH, **args)
        assert not control["induced_kernels"]["reused_components"]
        compare(ref, control)


def test_indexed_columns_with_cancelling_sources():
    # Two distinct terms feed individual flip edges, including exact
    # cancellations in the interior. Keep very small nonzero variants.
    for delta in (0., 2.**-40):
        m = glc.model(glc.unit_cell([1]), field=[0, 0, 3])
        a, b = m.add_spin(.5), m.add_spin(1., [.4])
        for shift, x in ((0, .25), (1, -.25+delta)):
            m.add_exchange(a, b, [shift], [[.125, 0, x], [0, -.125, 0], [x, 0, -.25]])
        fast = _induced(m, GRAPH, order=5, mean=True)
        assert fast["induced_kernels"]["reused_components"]
        compare(fast, _induced(m, GRAPH, order=5, mean=True, induced_optimizations=False))
        compare(fast, _induced(m, "sites", order=5, mean=True, compact_states=False))


def _minimum_support_budget(run):
    # Find the byte boundary independently of the ABI and scalar size.
    lo, hi = 0, 2 << 20
    reference = run(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        try:
            run(mid)
        except (ValueError, RuntimeError) as exc:
            assert "max_support_workspace_bytes" in str(exc)
            lo = mid
        else:
            hi = mid
    with pytest.raises((ValueError, RuntimeError), match="max_support_workspace_bytes"):
        run(hi - 1)
    result = run(hi)
    compare(result, reference)
    return hi, result


def test_induced_final_weight_batch():
    m = _branches()
    reference = _induced(m, "sites", order=6)
    def budget(cap, optimized=True, threads=1):
        need, result = _minimum_support_budget(
            lambda limit: _induced(m, GRAPH, order=6, threads=threads,
                                   induced_optimizations=optimized, worker_batch_size=cap,
                                   max_support_workspace_bytes=limit))
        compare(result, reference)
        return need

    # Six largest graphs, so cap 2 and 3 add exactly one weight each.
    one, two, three, full = (budget(cap) for cap in (1, 2, 3, 200))
    assert one < two < three < full
    assert two - one == three - two
    assert budget(0) == full
    assert budget(0, False) == two
    if glc.has_openmp:
        # The state-space guard also scales with thread count. Compare
        # automatic and explicit scheduling at the same concurrency.
        assert budget(0, False, 2) == budget(4, False, 2)
        assert budget(0, threads=2) == budget(32, threads=2)


def test_static_weight_passes_share_budget():
    make, m, kw = square()
    x = glc.spin("x", weights=[1, -1])
    z = glc.spin("z", weights=[1, -1])

    def response(limit, field, contact, algorithm=GRAPH, cap=1):
        c = make(m, order=3, algorithm=algorithm, **kw,
                 limits=dict(worker_batch_size=cap, max_support_workspace_bytes=limit))
        c.add_static_response(field, contact=contact, method="direct")
        return c.run(threads=1)

    field, _ = _minimum_support_budget(lambda l: response(l, x, None))
    contact, _ = _minimum_support_budget(lambda l: response(l, None, z))
    both, result = _minimum_support_budget(lambda l: response(l, x, z))
    assert both == max(field, contact)
    larger, other = _minimum_support_budget(lambda l: response(l, x, z, cap=2))
    assert larger > both
    compare(result, other)
    compare(result, response(1 << 28, x, z, "sites"))
