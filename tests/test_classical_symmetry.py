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
