"""Ground-state frequency moments. All physics checks use public calls."""
from math import comb, cos, pi, sin
import json

import pytest

import glc
import glc.experimental as experimental

solve = experimental.frequency_moments
x, y, z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
X = glc.spin([2, 0, 0])
axes = [z, z]


@pytest.mark.parametrize("algorithm", ["sites", "clusters"])
@pytest.mark.parametrize("compact", [True, False])
def test_diagonal_neighbour(algorithm, compact):
    # H=n_a+n_b+n_a n_b+t X_b. No perturbing term touches the measured site.
    # M4=1+15 <n_b> - 3t <X_b> + t² with t=lambda/4.
    m = glc.model()
    a = m.add_spin(.5, field=[0, 0, 1.5])
    b = m.add_spin(.5, [.5], field=[-.5, 0, 1.5])
    m.add_exchange(a, b, [0], [[0, 0, 0], [0, 0, 0], [0, 0, 1]])
    c = glc.ising(m, axes=axes, order=12, algorithm=algorithm,
                  limits={"compact_states":compact})
    q = {"a":glc.spin([2, 0, 0], weights=[1, 0])}
    expected = [1]
    for j in range(1, 7):
        coeff = ((-1)**(j-1)*(15*comb(2*j, j)/2 + 6*comb(2*j-2, j-1)) + (j == 1))
        expected.extend([0, coeff / 16**j])
    before = c.request()
    for powers in ([4], [4, 0, 1, 2, 3]):
        r = solve(c, q, powers=powers)
        assert r.powers == tuple(powers)
        value = r.frequency_moment("a", 4, per="cell")
        assert value.variable == "lambda" and value.order == 12
        assert value.coefficients == pytest.approx(expected, abs=2e-14, rel=0)
        assert r.frequency_moment_at("a", 4).coefficients == pytest.approx(expected)
        if 0 in powers:
            assert r.frequency_moment("a", 0).coefficients == (.5,) + (0,)*12
        else:
            with pytest.raises(ValueError, match="not requested"):
                r.frequency_moment("a", 0)
    assert c.request() == before


@pytest.mark.parametrize("algorithm", ["sites", "clusters"])
def test_conditional_and_three_spin_intermediate(algorithm):
    # H=sum n_i+t n_a X_b+t n_b X_c. The vacuum stays polarized.
    # (H-E)^2 X_a |0> = (1+t²)|100>+3t|110>+t²|111>.
    # Dropping the three-flip state would halve the last coefficient.
    for length in (2, 3):
        m = glc.model()
        sites = [m.add_spin(.5, field=[-.25 if i else 0, 0, 1]) for i in range(length)]
        for a, b in zip(sites, sites[1:]):
            m.add_exchange(a, b, [0], [[0]*3, [0]*3, [-.5, 0, 0]])
        q = {"a":glc.spin([2, 0, 0], weights=[1]+[0]*(length-1))}
        c = glc.ising(m, axes=[z]*length, order=6, algorithm=algorithm)
        r = solve(c, q, powers=[4])
        assert r.frequency_moment_at("a", 4).coefficients == pytest.approx(
            [1, 0, 11/16, 0, (length-1)/256, 0, 0])


@pytest.mark.parametrize("spin", [.5, 1, 1.5, 3])
def test_reference_shift_cross_channels_and_zero_order(spin):
    m = glc.model(field=[0, 0, 1.25])
    m.add_spin(spin)
    for c in [glc.ising(m, axes=[z], order=4, auxiliary_field=.25),
              glc.high_field(m, order=4, reference_fields=[[0,0,1.5]]),
              glc.high_field(m, order=4, reference_fields=[[0,0,1.5]], algorithm="sites")]:
        r = solve(c, glc.cartesian_spins(prefix=""), powers=range(7))
        for p in r.powers:
            expect = [spin/2*comb(p,n)*1.5**(p-n)*(-.25)**n for n in range(5)]
            assert r.frequency_moment("x", p).coefficients == pytest.approx(expect)
            assert r.frequency_moment("x", p, "y").coefficients == pytest.approx(
                [1j*v for v in expect])
            assert r.frequency_moment({"x":1,"y":1j}, p).coefficients == pytest.approx([0]*5)
            assert r.frequency_moment("z", p).coefficients == pytest.approx([0]*5)
            assert r.frequency_moment_at("z", p, delta=[17], connected=False).coefficients == (
                (spin**2 if not p else 0), 0, 0, 0, 0)
    bare = solve(glc.high_field(m, order=0), {"x":X}, powers=[11])
    assert bare.frequency_moment("x", 11).coefficients[0] == pytest.approx(2*spin*1.25**11)


def test_complex_local_probe_and_degeneracy(tmp_path):
    # Independent reference with two degenerate levels. Q is non-Hermitian.
    m = glc.model()
    a = m.add_local([[1,0,0],[0,3,0],[0,0,3]],
                    {"Q":[[2,0,0],[0,2,0],[1j,0,2]], "I":[[1,0,0],[0,1,0],[0,0,1]]},
                    v=[[1,0,0],[0,0,0],[0,0,0]])
    probe = {"q":glc.operator(a, "Q"),
             "remote":glc.product(m.cell.bond(a, a, [3]), "I", "Q")}
    r = solve(glc.local_product(m, order=4), probe, powers=[0, 3, 4])
    path = tmp_path / "saved.json"
    r.save(path)
    saved = experimental.GroundMomentsResult.load(path)
    assert saved.frequency_moment_at("q",0,connected=False).coefficients == (5,0,0,0,0)
    assert saved.frequency_moment_at("q",0,delta=[2],connected=False).coefficients == (4,0,0,0,0)
    assert saved.frequency_moment_at("remote",3,"q",delta=[3]).coefficients == (8,-12,6,-1,0)
    assert saved.frequency_moment_at("remote",3,"q",delta=[-3]).coefficients == (0,)*5
    assert saved.frequency_moment("remote",3,"q",momentum=[.5],per="cell").coefficients[0] == pytest.approx(-8j)
    assert saved.frequency_moment("q",4,per="cell").coefficients == (16,-32,24,-8,1)
    with pytest.raises(ValueError, match="per='cell'"):
        saved.frequency_moment("q",4)
    with pytest.raises(ValueError, match="GroundMomentsResult"):
        glc.Result.load(path)
    data = json.loads(path.read_text())
    data["ground_frequency_moments"]["moments"]["4"][0]["coefficients"].pop()
    with pytest.raises(ValueError, match="length"):
        experimental.GroundMomentsResult(data)


def test_grouped_images_arbitrary_exchange_and_chiral_phases(tmp_path):
    m = glc.model(field=[.04,.01,1.5])
    a = m.add_spin(.5, [0], g=[[1,.2,0],[0,1,.4],[.1,0,1]])
    b = m.add_spin(.5, [.35], field=[.1,-.1,1.7])
    j = [[.37,-.1,0],[.12,.2,.03],[.1,0,-.22]]
    m.add_exchange(a,b,[0],j)
    m.add_exchange(b,a,[1],-.18)
    probes = dict(x=glc.moment([.4,.3,.8]), B=glc.bond_operator(m.cell.bond(a,b,[0]), j))
    calculations = [glc.high_field(m, order=2), glc.local_product(m,order=2),
                    glc.local_product(m,order=2,blocks=[[a,b.at([-1])]],strong=[])]
    results = []
    for calc in calculations:
        r = solve(calc,probes,powers=[0,1,4,-1,-2,-3],threads=2 if glc.has_openmp else 1)
        path = tmp_path / "result.json"
        r.save(path)
        saved = experimental.GroundMomentsResult.load(path)
        values = []
        for p in r.powers:
            for u,v in (("B","x"), ("B","B"), ("x","B"), (("x",0),("x",1))):
                for q in ([.26],[-.41]):
                    values.extend(saved.frequency_moment(u,p,v,momentum=q).coefficients)
                for d in range(-2,3):
                    values.extend(saved.frequency_moment_at(u,p,v,delta=[d]).coefficients)
            assert r.frequency_moment_at(("x",a),p,("x",b),delta=[1]).coefficients == pytest.approx(
                saved.frequency_moment_at(("x",0),p,("x",1),delta=[1]).coefficients)
        results.append(values)
    for values in results[1:]:
        assert values == pytest.approx(results[0],abs=2e-13,rel=2e-13)


def test_boundary_xx_moments():
    # HT116 Eq. (2.5). Removing the polarizing field from the one-flip
    # spectrum gives the even local spectral moments of the open XX chain.
    m = glc.model(field=[0, 0, 2])
    sites = [m.add_spin(.5) for _ in range(14)]
    for a, b in zip(sites, sites[1:]):
        m.add_exchange(a, b, [0], [[1,0,0], [0,1,0], [0,0,0]])
    r = solve(glc.high_field(m, order=12), {"x":X}, powers=range(2,13,2))
    for k in range(1,7):
        for j in range(7):
            image = comb(2*k,k-j-1) if k>j else 0
            expected = (comb(2*k,k)-image)/4**k
            value = r.frequency_moment_at(("x", sites[j]), 2*k)
            assert value.coefficients[2*k] == expected
            assert not any(value.coefficients[2*k+1:])


def test_ising_xxz_infinite_chain_real_space_and_tiling():
    # I006 Table II. Fourth neighbour in the two-site translation cell.
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5,[.5])
    m.add_exchange(a,b,[0],1)
    m.add_exchange(b,a,[1],1)
    axes = [z, [0,0,-1]]
    c = glc.ising(m,axes=axes,order=10)
    r = solve(c,{"x":X,"z":glc.spin([0,0,2])},powers=[0,4])
    longitudinal = r.frequency_moment_at(("z",a),0,delta=[2],connected=False)
    transverse = r.frequency_moment_at(("x",a),0,delta=[2])
    assert longitudinal.coefficients[::2] == (1,-2,.5,2.375,-2.25,.5546875)
    assert transverse.coefficients[::2] == (0,0,.75,-1.0625,.4921875,-.11328125)
    # Uniform Sz commutes with the whole XXZ Hamiltonian. Its connected
    # weight and every positive moment vanish at each order.
    for p in r.powers:
        assert r.frequency_moment("z", p).coefficients == pytest.approx([0]*11, abs=2e-13)
    baseline = r.frequency_moment("x",4,momentum=[.33]).truncate(5)
    visits = []
    for options in ({}, dict(compact_states=False), dict(max_local_workspace_bytes=120000)):
        small = glc.ising(m,axes=axes,order=5,limits=options)
        v = solve(small,{"x":X},powers=[4],progress=lambda i,n: visits.append(i))
        assert v.frequency_moment("x",4,momentum=[.33]).coefficients == pytest.approx(
            baseline.coefficients, rel=0, abs=2e-13)
        if not options:
            unbatched = v["peak_batch_dense_workspace_estimate"]
        if "max_local_workspace_bytes" in options:
            assert v["peak_batch_dense_workspace_estimate"] <= 120000 < unbatched
    assert visits


def test_interacting_spin_one_moments():
    # Independent DHF065 chain identities. M0=f-t f', M1=-t f',
    # <Z (H-E-2)^2 Z> starts at t^6 (see the axial derivation).
    m = glc.model()
    a,b = [m.add_spin(1,[u],onsite=[[1,0,0],[0,0,0],[0,0,1]]) for u in (0,.5)]
    m.add_exchange(a,b,[0],[[1,0,0],[0,0,0],[0,0,0]])
    m.add_exchange(b,a,[1],[[0,0,0],[0,1,0],[0,0,0]])
    r = solve(glc.high_field(m,order=8),{"z":glc.spin(z)},powers=range(5))
    for p in r.powers:
        row = r.frequency_moment_at(("z",a),p).coefficients
        assert row[:5] == pytest.approx([0,0,2**(p-1),0,2**p*(-9/8+p*3/8)],
                                       rel=0,abs=2e-13)
        if p<=1:
            for n,v in [(6,-19/32),(8,309/256)]:
                assert row[n] == pytest.approx(v*((p==0)-n),rel=0,abs=2e-13)


@pytest.mark.parametrize("kappa",[0, .05, -.05])
def test_projected_honeycomb_spectrum(kappa):
    # DHF082 cones, Eq. (49). The signed mass contributes to every odd
    # exchange power, including in M4. Keep both bands through degeneracies.
    cell = glc.unit_cell([.5,3**.5/2],[-.5,3**.5/2])
    a,b = cell.add_site([0,0]), cell.add_site([0,1/3**.5])
    m = glc.model(cell,spin=.5,field=[0,0,8])

    def exchange(t):
        return [[0,-2*t,0],[2*t,0,0],[0,0,0]]

    for shift in [[0,0],[1,0],[0,1]]:
        m.add_exchange(a,b,shift,exchange(2))
    for shift in [[1,0],[0,-1],[-1,1]]:
        m.add_exchange(a,a,shift,exchange(-2*kappa))
        m.add_exchange(b,b,shift,exchange(2*kappa))
    r = solve(glc.high_field(m,order=4),{"A":glc.spin(x,weights=[1,0])},powers=range(5))
    for q in ([0,0],[.5,0],[.17,-.29],[1/3,-1/3],[-1/3,1/3]):
        u,v = [2*pi*r for r in q]
        mass = 4*kappa*(sin(u)-sin(v)+sin(v-u))
        square = 4*((1+cos(u)+cos(v))**2+(sin(u)+sin(v))**2)+mass**2
        for p in r.powers:
            values = r.frequency_moment("A",p,momentum=q).coefficients
            expected = [comb(p,n)*8**(p-n)*(mass if n%2 else 1)*square**(n//2)/8
                        for n in range(5)]
            assert values == pytest.approx(expected,rel=2e-15,abs=2e-13)


@pytest.mark.parametrize("bad", [[], [True], [-2**31], [1.5], [1,1], ["4"], "4", [2**32]])
def test_bad_powers(bad):
    m = glc.model(field=z)
    m.add_spin(.5)
    with pytest.raises(ValueError,match="power"):
        solve(glc.high_field(m,order=1),{"x":X},powers=bad)


def test_rejections_and_budgets():
    m = glc.model(field=z)
    a = m.add_spin(.5)
    m.add_exchange(a,a,[1],.2)
    for lim in ("max_states","max_support_workspace_bytes","max_local_workspace_bytes","max_clusters"):
        with pytest.raises((ValueError,RuntimeError),match=lim):
            solve(glc.high_field(m,order=4,limits={lim:1}),{"x":X},powers=[4])
    for calc in (glc.ising(m,axes=[z],order=3,arithmetic="rational"),
                 glc.high_temperature(m,order=4), glc.frequency_moments(m,order=4),
                 glc.high_field(m,order=4,symmetry=True)):
        with pytest.raises(ValueError):
            solve(calc,{"x":X},powers=[4])
    calc = glc.high_field(m,order=3)
    raw = solve(calc, {"x": X}, powers=[4])["input"].copy()
    del raw["ground_frequency_moments"]
    with pytest.raises(ValueError, match="experimental"):
        glc.run(raw)
    calc.add_excitations()
    with pytest.raises(ValueError,match="other measurements"):
        solve(calc,{"x":X},powers=[4])
    with pytest.raises((ValueError,RuntimeError),match="stable"):
        solve(glc.ising(m,axes=[[0,0,-1]],order=3),{"x":X},powers=[4])
    with pytest.raises(ValueError,match="Hermitian"):
        bad = glc.model()
        a = bad.add_local([[0,0],[0,1]],{"p":[[0,1],[0,0]]})
        bad.add_product(a,"p",a,"p",[1],1)
        solve(glc.local_product(bad,order=2),{"p":glc.operator(a,"p")},powers=[1])


@pytest.mark.parametrize("power", [-1, -2, -3, -4, -7])
@pytest.mark.parametrize("mixed", [False, True])
def test_reduced_inverse_rotating_vacuum(power, mixed, tmp_path):
    # H=lambda X - Z + scalar. For A=X+7I the entire elastic series must
    # disappear. |<1|A|0>|^2 = 1/(1+lambda^2), gap=2 sqrt(1+lambda^2).
    m = glc.model()
    a = m.add_local([[3, 0], [0, 5]], {"A": [[7, 1], [1, 7]]},
                    v=[[.25, 1], [1, .25]])
    c = glc.local_product(m, order=10)
    r = solve(c, {"a": glc.operator(a, "A")}, powers=[2, power, 0, 1] if mixed else [power])
    r.save(tmp_path/"moments.json")
    s = experimental.GroundMomentsResult.load(tmp_path/"moments.json")
    expected = [2.**power]
    for n in range(1, 6):
        expected.extend([0., expected[-1]*(power/2-n)/n])
    assert s.frequency_moment("a", power, per="cell").coefficients == pytest.approx(
        expected, rel=1e-14, abs=2e-14)
    assert s.frequency_moment_at("a", power).coefficients == pytest.approx(expected)
    if mixed:
        assert s.frequency_moment("a", 2, per="cell").coefficients == pytest.approx([4]+[0]*10)
    else:
        assert not r["ground_frequency_moments"]["means"]
    with pytest.raises(ValueError, match="not requested"):
        s.frequency_moment("a", -8, per="cell")


def test_inverse_moment_uses_both_excitation_energies():
    m = glc.model()
    m.add_spin(.5, field=z)
    m.add_spin(.5, [.5], field=[0, 0, 2])
    r = solve(glc.high_field(m, order=0), {"x": X}, powers=[-1, -3])
    a, b = [r.frequency_moment("x", p, per="cell") for p in r.powers]
    assert a.coefficients == (1.5,)
    assert b.coefficients == (1.125,)
    assert (a/b).coefficients == pytest.approx([4/3])


@pytest.mark.parametrize("algorithm", ["sites", "clusters"])
@pytest.mark.parametrize("arithmetic", ["floating", "quad"])
def test_inverse_susceptibility_ising(algorithm, arithmetic):
    if arithmetic == "quad" and not glc.has_quad:
        pytest.skip("quad build unavailable")
    m = glc.model(field=[.08, -.1, .9])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[.2, .12, 0], [-.09, .1, .03], [.04, .07, -.4]])
    q = glc.spin([.25, .5, 1])
    c = glc.ising(m, axes=[z], order=4, algorithm=algorithm, arithmetic=arithmetic)
    moments = solve(c, {"q": q}, powers=[-3, -1])
    c.add_static_response(q)
    chi = c.run().static_response().susceptibility
    assert moments.frequency_moment("q", -1).coefficients == pytest.approx(
        [x/2 for x in chi.coefficients], rel=0, abs=2e-13)


def test_inverse_mixed_tiles_and_stability():
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], 1)
    m.add_exchange(b, a, [1], 1)
    rows = []
    for limits in ({}, {"compact_states": False}, {"max_local_workspace_bytes": 120000}):
        c = glc.ising(m, axes=[z, [0,0,-1]], order=5, limits=limits)
        r = solve(c, {"x":X}, powers=[-3, 4, -1])
        rows.append([v for p in r.powers for v in r.frequency_moment(
            "x", p, momentum=[.33]).coefficients])
    for row in rows[1:]:
        assert row == pytest.approx(rows[0], rel=0, abs=2e-13)
    assert r["peak_batch_dense_workspace_estimate"] <= 120000
    bad = glc.model(field=z)
    bad.add_spin(.5)
    with pytest.raises((ValueError, RuntimeError), match="stable"):
        solve(glc.ising(bad, axes=[[0,0,-1]], order=3), {"x":X}, powers=[-3])
