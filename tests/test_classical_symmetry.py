"""Classical reductions must preserve the measure and every source."""
import pytest
import glc

spatial = pytest.mark.skipif(not glc.has_spglib, reason="spglib unavailable")
x, y, z = glc.spin_components()
swap = [[0,1,0],[1,0,0],[0,0,1]]
identity = [[1,0,0],[0,1,0],[0,0,1]]


def square(spec, j=1, k=1):
    c = glc.unit_cell([1,0], [0,1])
    i = c.add_site([0,0])
    m = glc.model(c, spin=spec)
    m.add_exchange(i,i,[1,0],j)
    m.add_exchange(i,i,[0,1],k)
    return m, i


def compare(calc, expect_hits=True):
    base = glc.run(calc.request(), symmetry=False)
    result = calc.run()
    assert set(result.series_names) == set(base.series_names)
    for key in base.series_names:
        want = base.series(key).coefficients
        if isinstance(base, glc.ExactResult):
            assert result.series(key).coefficients == want
        else:
            assert result.series(key).coefficients == pytest.approx(want, abs=1e-13, rel=1e-13)
    info = result["symmetry"]
    if expect_hits:
        assert info["clusters_reused"] > 0
        assert result["classical"]["evaluated_weights"] < base["classical"]["evaluated_weights"]
    return base, result


@spatial
@pytest.mark.parametrize("spec", [glc.classical_spin(4), glc.classical_ising(axis=[1,2,3]),
                                  glc.classical_planar(normal=[3,4,0]), glc.classical_heisenberg()])
@pytest.mark.parametrize("mode", ["floating","quad","rational"])
def test_fixed(spec, mode):
    if mode=="quad" and not glc.has_quad or mode=="rational" and not glc.has_exact:
        pytest.skip("optional arithmetic")
    if mode=="rational" and spec == glc.classical_ising(axis=[1,2,3]):
        spec = glc.classical_ising(axis=[3,4,0])
    m, i = square(spec)
    d = spec.d
    m.set_field(i,[1]+[0]*(d-1))
    c = glc.high_temperature(m,order=4,arithmetic=mode,symmetry=True,limits={"thermal_graphs":False})
    c.add_observable("q",glc.spin([0,1]+[0]*(d-2)))
    base, r = compare(c)
    assert r["symmetry"]["verified_operations"] == 8
    assert r["classical"]["cache_hits"] == 0


@spatial
@pytest.mark.parametrize("action", ["axial", "signed_permutations", "spin_space"])
def test_compass_sources_and_correlation(action):
    m,i = square(glc.classical_heisenberg(),[[2,0,0],[0,1,0],[0,0,3]],
                 [[1,0,0],[0,2,0],[0,0,3]])
    sym = dict(enabled=True,action=action)
    c = glc.high_temperature(m,order=3,symmetry=sym,limits={"thermal_graphs":False})
    free = glc.symmetry(c.request())
    assert free["verified_operations"] > 4
    c.add_observable("x",glc.spin([1,0,0]))
    c.add_static_structure_factor(glc.cartesian_spins(prefix=""))
    base, r = compare(c, False)
    assert r["symmetry"]["verified_operations"] < free["verified_operations"]
    for a in "xyz":
        for b in "xyz":
            for q in [[.25,.1],[.15,.4]]:
                assert r.covariance(a,b,momentum=q).coefficients == pytest.approx(
                    base.covariance(a,b,momentum=q).coefficients,abs=1e-14)
    assert "static_structure" in r["symmetry"]["passes"]


def explicit(rotation, spin):
    return dict(enabled=True,action="explicit",generators=[dict(rotation=rotation,spin=spin)])


@pytest.mark.parametrize("mode", ["floating", "rational"])
def test_explicit_on_and_asymmetric_polynomial(mode):
    if mode=="rational" and not glc.has_exact:
        pytest.skip("GMP unavailable")
    m,i = square(glc.classical_spin(4))
    u,v,w,t = glc.spin_components(4)
    m.set_onsite(i, u**4+v**4+u*v*w*t)
    spin = [row+[0] for row in swap]+[[0,0,0,1]]
    def make():
        return glc.high_temperature(m, order=4, symmetry=explicit(swap,spin), arithmetic=mode,
                                    limits={"thermal_graphs": False})
    compare(make())
    m.set_onsite(i, u**4+v**4+u*v*w*t+u**6)
    with pytest.raises(ValueError, match="onsite"):
        make().run()
    spin[0][1]=2
    with pytest.raises(ValueError, match="orthogonality"):
        make().run()


def test_endpoint_reversal_and_small_field():
    # Reflection exchanges the two sites. A nonsymmetric exchange requires
    # simultaneous spin transformation and reversed legs.
    c = glc.unit_cell([1])
    a,b = c.add_site([.25]), c.add_site([.75])
    m = glc.model(c, spin=glc.classical_heisenberg())
    j = [[2,3,0],[1,2,0],[0,0,4]]
    t = m.add_exchange(a,b,[0],j)
    m.add_exchange(b,a,[1],j)
    sym = explicit([[-1,0,0],[0,1,0],[0,0,1]],swap)
    def make():
        return glc.high_temperature(m,order=4,symmetry=sym,limits={"thermal_graphs":False})
    k = make()
    k.add_observable("z",glc.spin([0,0,1]))
    k.add_static_structure_factor({"z": glc.spin([0,0,1]),"b":glc.bond_energy(t)})
    base,r = compare(k,False)
    assert r["symmetry"]["passes"]["static_structure"]["clusters_reused"]>0
    for a1 in ["b","z"]:
        assert base.variance(a1,momentum=[.37]).coefficients == pytest.approx(
            r.variance(a1,momentum=[.37]).coefficients)
    sym["generators"][0]["spin"]=identity
    with pytest.raises(ValueError,match="exchange"):
        make().run()
    sym["generators"][0]["spin"]=swap
    m.set_field(a,[0,0,1e-18])
    with pytest.raises(ValueError,match="onsite"):
        make().run()


def test_local_subspace_and_source_rejections():
    m,i = square(glc.classical_planar(normal=[0,0,1]))
    def make(spin):
        return glc.high_temperature(m, order=4,symmetry=explicit(swap,spin))
    with pytest.raises(ValueError, match="spin_subspace"):
        make([[1,0,0],[0,0,1],[0,1,0]]).run()
    c=make(swap)
    c.add_observable("x",glc.spin([1,0,0]))
    with pytest.raises(ValueError, match="source"):
        c.run()


def equal_series(actual, control):
    assert actual.series_names == control.series_names
    for key in control.series_names:
        a, b = actual.series(key).coefficients, control.series(key).coefficients
        if isinstance(control, glc.ExactResult):
            assert a == b
        else:
            assert a == pytest.approx(b, abs=2e-13, rel=2e-13), key


@spatial
@pytest.mark.parametrize("mode", ["floating", "quad", "rational"])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_growth_and_graph_reuse_are_independent(mode, n):
    if mode == "quad" and not glc.has_quad or mode == "rational" and not glc.has_exact:
        pytest.skip("optional arithmetic")
    m, i = square(glc.classical_spin(n), -1, -1)
    axis = [0,0,1] if n == 1 else [1,1,0]
    m.set_field(i, axis)

    def run(symmetry=True, **limits):
        calc = glc.high_temperature(m, algorithm="clusters", order=5, field_order=4, arithmetic=mode,
                                    symmetry=symmetry, limits=limits)
        calc.add_observable("u", glc.spin(axis))
        return calc.run(threads=1)

    control = run(False, thermal_graphs=False)
    reduced = run()
    for r in (reduced, run(thermal_graphs=False), run(thermal_orbits=False),
              run(selection_rules=False), run(kernel_cache_bytes=1)):
        equal_series(r,control)
    meta = reduced["classical"]
    assert meta["orbit_enumeration"]
    assert meta["stored_supports"] < reduced["cluster_count"] == control["cluster_count"]
    assert meta["stored_supports"] == meta["cache_hits"] + meta["evaluated_weights"]
    assert meta["supports_by_size"] == control["classical"]["supports_by_size"]
    assert reduced["symmetry"]["clusters_reused"] + meta["stored_supports"] == reduced["cluster_count"]
    assert not run(thermal_orbits=False)["classical"]["orbit_enumeration"]


@spatial
def test_stabilizers_repeated_children_and_cluster_guard():
    m, _ = square(glc.classical_ising(), -1, -1)

    def run(**limits):
        calc = glc.high_temperature(m, algorithm="clusters", order=6, symmetry=True, limits=limits)
        calc.add_observable("s", glc.spin([0,0,1]))
        return calc.run(threads=1)

    fast = run()
    meta = fast["classical"]
    # Single links and straight paths have stabilizers. A bent path has
    # multiple embeddings of the same one-link child.
    assert meta["supports_by_size"][:2] == [2,6]
    assert 1 < meta["stored_supports"] < fast["cluster_count"]
    assert fast.susceptibility("s").coefficients[:5] == pytest.approx([0,1,4,12,104/3])
    cap = meta["stored_supports"]
    equal_series(run(max_clusters=cap), fast)
    for limits in (dict(max_clusters=cap-1), dict(max_clusters=cap, thermal_orbits=False),
                   dict(max_support_workspace_bytes=1)):
        with pytest.raises(RuntimeError,match="max_clusters|max_support_workspace_bytes"):
            run(**limits)


def test_nonclosed_maps_reuse_without_reducing_growth():
    # A single quarter-turn verifies, but its square and inverse are missing.
    rotate = [[0,-1,0],[1,0,0],[0,0,1]]
    m, _ = square(glc.classical_ising(),-1,-1)
    s = explicit(rotate,identity)
    calc = glc.high_temperature(m, order=5, symmetry=s, limits={"thermal_graphs":False})
    base, r = compare(calc)
    assert not r["classical"]["orbit_enumeration"]
    assert r["classical"]["stored_supports"] == base["cluster_count"]
    assert r["symmetry"]["clusters_reused"] > 0


@pytest.mark.skipif(not glc.has_openmp, reason="needs OpenMP")
@pytest.mark.parametrize("symmetry", [False, True])
@pytest.mark.parametrize("capacity", [0, 1024, 1<<24])
def test_stable_parallel_graph_selection(symmetry, capacity):
    # Exercise in-batch duplicates and deterministic admission as cache fills.
    m, _ = square(glc.classical_ising(),-1,-1)
    sym = explicit(swap, identity) if symmetry else False

    def run(workers, prepare, orbits=True):
        c = glc.high_temperature(m, order=8, symmetry=sym, limits={
            "kernel_cache_bytes":capacity, "thermal_parallel_prepare":prepare,
            "parallel_enumeration":workers > 1, "thermal_orbits":orbits})
        c.add_observable("s",glc.spin([0,0,1]))
        return c.run(threads=workers)

    for orbits in ([True,False] if symmetry else [False]):
        one, many, serial = run(1,True,orbits), run(3,True,orbits), run(3,False,orbits)
        assert one["series"] == many["series"] == serial["series"]
        for key in ("cache_bytes","cache_hits","evaluated_weights","stored_supports","supports_by_size"):
            assert one["classical"][key] == many["classical"][key] == serial["classical"][key]
        assert many["classical"]["cache_bytes"] <= capacity
        assert serial["classical"]["grouping_workers"] == one["classical"]["grouping_workers"] == 1
        if capacity or symmetry:
            assert many["classical"]["grouping_workers"] > 1


@spatial
@pytest.mark.parametrize("graphs", [True, False])
def test_static_orbits_preserve_all_placements(graphs):
    # The two bond midpoints are inequivalent within a cell. Recover both,
    # including the reverse ordered product at a generic momentum.
    cell = glc.unit_cell([1,0],[0,1])
    a = cell.add_site([0,0])
    m = glc.model(cell,spin=glc.classical_ising(),field=[0,0,.125])
    horizontal = m.add_exchange(a,a,[1,0],-1)
    vertical = m.add_exchange(a,a,[0,-1],-1)
    q = [.137,-.263]
    probes = {"s":glc.spin([0,0,1]),
              "b":glc.bond_operator([horizontal.bond, vertical.bond],1)}

    def run(sym, **limits):
        c = glc.high_temperature(m,order=4,symmetry=sym,limits=dict(thermal_graphs=graphs,**limits))
        c.add_expectation("s",probes["s"])
        c.add_static_structure_factor(probes,momenta=[[0,0],q])
        return c.run(threads=3 if glc.has_openmp else 1)

    fast, old, plain = run(True), run(True,thermal_orbits=False), run(False)
    d = fast["static_calculation"]["classical"]
    assert d["orbit_enumeration"] and d["stored_supports"] < d["marked_supports"]
    assert d["marked_supports"] == plain["static_calculation"]["classical"]["marked_supports"]
    for ref in (old, plain):
        equal_series(fast,ref)
        for first in probes:
            for second in probes:
                rows = ref.connected_correlations(first,second)
                actual = fast.connected_correlations(first,second)
                for delta in set(rows) | set(actual):
                    assert actual.get(delta,(0,)*5) == pytest.approx(
                        rows.get(delta,(0,)*5), rel=2e-13, abs=2e-13)
                assert fast.covariance(first,second,momentum=q).coefficients == pytest.approx(
                    ref.covariance(first,second,momentum=q).coefficients, rel=2e-13, abs=2e-13)


@pytest.mark.skipif(not glc.has_openmp, reason="needs OpenMP")
def test_tight_grouping_workspace_keeps_serial_result():
    m, _ = square(glc.classical_ising(), -1, -1)
    def run(**limits):
        c = glc.high_temperature(m, algorithm="clusters", order=7, limits=limits)
        c.add_observable("m", glc.spin([0,0,1]))
        return c.run(threads=3)
    serial = run(thermal_parallel_prepare=False)
    cap = serial["classical"]["support_bytes_estimate"]
    limited = run(max_support_workspace_bytes=cap)
    assert limited["series"] == serial["series"]
    assert limited["classical"]["support_bytes_estimate"] <= cap
    assert limited["classical"]["grouping_workers"] == 1
    assert limited["classical"]["cache_hits"] == serial["classical"]["cache_hits"]


def test_translation_exchanging_two_basis_sites():
    # The nonidentity operation squares to a whole-cell translation.
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    b = cell.add_site([.5])
    m = glc.model(cell,spin=glc.classical_ising(),field=[0,0,.25])
    m.add_exchange(a,b,[0],-1)
    m.add_exchange(b,a,[1],-1)
    sym = dict(enabled=True,action="explicit",
               generators=[dict(rotation=identity, translation=[.5,0,0],spin=identity)])
    calc = glc.high_temperature(m,order=5,symmetry=sym,limits={"thermal_graphs":False})
    calc.add_observable("s",glc.spin([0,0,1]))
    calc.add_static_structure_factor({"s":glc.spin([0,0,1])},momenta=[[.271]])
    plain, reduced = compare(calc)
    for result in (reduced["classical"], reduced["static_calculation"]["classical"]):
        assert result["orbit_enumeration"]
    for left in range(2):
        for right in range(2):
            for displacement in range(-3,4):
                assert reduced.correlation(left,right,[displacement]) == pytest.approx(
                    plain.correlation(left,right,[displacement]),abs=2e-13,rel=2e-13)
