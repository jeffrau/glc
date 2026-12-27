from pathlib import Path
import json
import math
import os
import subprocess

import pytest

import glc

WORKERS = 4 if glc.has_openmp else 1


def ladder(y=0.4):
    b = glc.Block()
    l = b.add_spin(0.5, [0, 0])
    r = b.add_spin(0.5, [0, 0.5])
    b.add_exchange(l, r, J=1)
    m = glc.Model()
    v = m.add_site(b)
    for a, j, k in [(l,l,1), (r,r,1), (l,r,y), (r,l,y)]:
        m.add_exchange(v[a], v[j], [1], k)
    return m


def test_local_bond_cancellation_survives_python_roundtrip():
    # At the disorder line first-order hopping vanishes. The next binary64
    # input must survive the Python-to-JSON conversion and the native sum.
    for leg in (0.5, math.nextafter(0.5, 1.0)):
        block = glc.Block()
        left, right = block.add_spin(0.5), block.add_spin(0.5)
        block.add_exchange(left, right, 1)
        model = glc.Model()
        dimer = model.add_site(block)
        model.add_exchange(dimer[right], dimer[left], [1], 1)
        model.add_exchange(dimer[left], dimer[left], [1], 0.5)
        model.add_exchange(dimer[right], dimer[right], [1], leg)
        cfg = model.request(order=6, excitations=True, wave_storage="sparse",
                            limits=dict(max_states=20000))
        result = glc.run(cfg)
        hops = [row["coefficients"][1] for row in result["hopping"]
                if row["delta"][0] == 1 and row["a"] == row["b"]]
        assert len(hops) == 3
        assert all(complex(*value) == (leg - 0.5) / 4 for value in hops)
        if leg == 0.5:
            assert result["largest_cluster_states"] <= 370


def test_singlet_and_interference(tmp_path):
    cfg = ladder().request(order=3, probes=[dict(kind="spin")], momenta=[[0, 0], [0, 1]])
    out = glc.run(cfg)
    assert out["blocks_per_cell"] == 1 and out["sites_per_cell"] == 2
    assert len(out["excitation_flavors"]) == 3
    assert out.series("energy_per_cell").coefficients[:3] == pytest.approx([-.75, 0, -.135])
    assert out.series("energy_per_site").coefficients[2] == pytest.approx(-.0675)
    assert out.series("one_particle_weight_q0_probe0").coefficients[0] == pytest.approx(0)
    assert out.series("one_particle_weight_q1_probe0").coefficients[0] == pytest.approx(0.5)
    file = tmp_path / "local.json"
    out.save(file)
    points = glc.Result.load(file).spectrum([[0, 1]], at=0.2)
    if binary := os.environ.get("GLC_TEST_BINARY"):
        for action, kwargs, target in [
            ("spectrum", ["--at","0.2"], points),
            ("band-series", ["--direction","[1]"], out.band_branches([[0,1]], direction=[1])),
        ]:
            result = subprocess.check_output([binary, action, file, "--momenta", "[[0,1]]", *kwargs])
            assert json.loads(result) == target
    assert points[0]["degenerate_groups"][0]["bands"] == [0,1,2]
    assert points[0]["total_tensor_series"] == out["dynamics"]["momenta"][1]["total_tensor_series"]
    assert glc.run(cfg, threads=WORKERS)["hopping"] == out["hopping"]


def test_raw_operator_and_thermal():
    m = glc.Model()
    a = m.add_local([[0,0],[0,2]], {"X":[[0,1],[1,0]], "Y":[[0,-1j],[1j,0]]})
    m.add_product(a, "X", a, "X", [1], .25)
    cfg = m.request(order=4, excitations=True, momenta=[[0],[.5]])
    x = glc.run(cfg)
    assert "energy_per_site" not in x.series_names
    assert x.series("energy_per_cell").coefficients[2] == pytest.approx(-1/64)
    assert [p["series"]["coefficients"][1] for p in x["bands"]] == pytest.approx([.5,-.5])
    json.dumps(cfg)
    m = glc.Model()
    a = m.add_local([[0,0],[0,0]], {"P":[[0,0],[0,1]]})
    m.add_product(a, "P", a, "P", [1])
    thermal = glc.run(m.request(kind="high_temperature",order=3))
    assert thermal.series("log_partition_per_cell").coefficients[:2] == pytest.approx([math.log(2),-.25])
    with pytest.raises(ValueError,match="degenerate local vacuum"):
        glc.run(m.request())


def test_unsupported_local_requests():
    m = ladder()
    for kw in [dict(excitation_levels=[[1]]),dict(arithmetic="rational"),dict(kind="ising"),
               dict(algorithm="sites"),dict(excitations=False,probes=[dict(kind="spin")])]:
        with pytest.raises((ValueError, RuntimeError)):
            glc.run(m.request(**kw))
    with pytest.raises(ValueError):
        glc.Block().add_spin(.6)
    b = glc.Block()
    i = b.add_spin(.5)
    c = glc.Block()
    with pytest.raises(ValueError):
        b.add_exchange(i, c.add_spin(.5), J=1)
    with pytest.raises(ValueError):
        glc.run(m.request(limits={"max_states": -1}))


def test_hard_core_triplets(tmp_path):
    cfg = ladder(1).request(order=2, two_particle=True, limits={"max_states": 512})
    result = glc.run(cfg)
    assert result.two_particle.flavor_blocks == (0, 0, 0)
    assert all(t[2] != (0, 0, 0) for t in result.two_particle.pair_types)
    path = tmp_path / "paired.json"
    result.save(path)
    point = glc.Result.load(path).pair_spectrum([[0]], at=.25, cutoff=5, mesh=12)[0]
    assert len(point["box_energies"]) == 45
    assert point["box_energies"] == pytest.approx([1.5]+[1.75]*3+[2]*36+[2.25]*5)
    bad = result.to_dict()
    bad["two_particle"]["pair_types"][0].update(a=0,b=1,relative=[0,0,0])
    with pytest.raises(ValueError):
        glc.Result(bad)


def test_pair_probe_normalization():
    probe = dict(kind="components", components=[
        dict(a=0, left="S0.z", b=0, right="S0.z", delta=[1])])
    result = glc.run(ladder(1).request(order=2, two_particle=True, probes=[probe],
                                      momenta=[[0]], limits=dict(max_states=512)))
    # Sz on the left spin creates an amplitude 1/2 on each dimer.
    weights = result.series("two_particle_weight_q0_probe0").coefficients
    assert weights == pytest.approx([1/32,0,0])
    # A bond probe has a bare amplitude. There is no additional weight order.
    assert result.pair_weight_series([[0]])[0]["known_order"] == 2
    point = result.pair_spectrum([[0]],at=.1,cutoff=5,mesh=16)[0]
    assert point["response"]["total_tensor"][0][0][0] == pytest.approx(1/32)
    assert point["response"]["sum_rule_residual"] < 1e-13


def test_band_branches_and_curvature(tmp_path):
    result = glc.run(ladder(0).request(order=4, excitations=True, limits=dict(max_states=1024)))
    point = result.band_branches([[.5]], direction=[1])[0]
    assert len(point["branches"]) == 1
    triplet = point["branches"][0]
    assert triplet["multiplicity"] == 3
    assert triplet["energy"][:4] == pytest.approx([1, -1, .5, .25])
    assert triplet["slope"] == pytest.approx([0]*5, abs=1e-12)
    assert triplet["curvature"][:3] == pytest.approx([0, 4*math.pi**2, 4*math.pi**2])
    # Unequal bare energies with a hopping 2 lambda cos(2 pi q).
    # Insert the exact matrix polynomial into the saved numerical schema.
    m = glc.Model()
    for gap in [1., 3.]:
        m.add_local([[0,0],[0,gap]], {})
    data = glc.run(m.request(order=4, excitations=True)).to_dict()
    for a in [0, 1]:
        for shift in [-1, 1]:
            data["hopping"].append(dict(a=a, b=1-a, delta=[shift,0,0],
                                        coefficients=[[0,0],[1,0],[0,0],[0,0],[0,0]]))
    mixed = glc.Result(data)
    lower, upper = mixed.band_branches([[0]],direction=[1])[0]["branches"]
    assert lower["energy"] == pytest.approx([1,0,-2,0,2])
    assert upper["energy"] == pytest.approx([3,0,2,0,-2])
    assert lower["curvature"] == pytest.approx([0,0,16*math.pi**2,0,-32*math.pi**2])
    assert upper["curvature"] == pytest.approx([-x for x in lower["curvature"]])
    # A delayed degeneracy splits at order two except at a band crossing.
    for term in data["hopping"]:
        if term["a"] == term["b"]:
            term["coefficients"][0] = [1,0]
        else:
            term["coefficients"][1:3] = [[0,0],[1,0]]
    split, crossing = glc.Result(data).band_branches([[0],[.25]],direction=[1])
    assert [b["splitting_order"] for b in split["branches"]] == [2,2]
    assert crossing["branches"][0]["multiplicity"] == 2
    assert crossing["branches"][0]["derivative_status"] == "unresolved_crossing"
    branch, = glc.Result(data).branches([.25], direction=[1])
    assert branch.multiplicity == 2 and branch.slope is None and branch.curvature is None
    point, = glc.Result(data).spectrum([[.25]])
    level, = point.levels
    assert level.multiplicity == 2
    with pytest.raises(ValueError, match="add_dynamical"):
        level.weight("z")
    with pytest.raises(ValueError, match="add_dynamical"):
        point.total_weight_series("z")


def test_formal_band_checks_before_fourier_cancellation():
    m = glc.Model()
    m.add_local([[0,0],[0,1]], {})
    data = glc.run(m.request(order=1, excitations=True)).to_dict()
    for shift, x in ((1, 1.e10), (-1, math.nextafter(1.e10, 0.))):
        data["hopping"].append(dict(a=0,b=0,delta=[shift,0,0],coefficients=[[0,0],[x,0]]))
    branch = glc.Result(data).band_branches([[.5]], direction=[1])[0]["branches"][0]
    assert branch["slope"] == [0,0]
    assert branch["energy"] == pytest.approx([1,-2.e10])
    data["hopping"][-1]["coefficients"][1] = [0,0]
    with pytest.raises((ValueError,RuntimeError), match="non-Hermitian"):
        glc.Result(data).band_branches([[0]])


def test_field_derivatives_and_ordered_product():
    x = dict(kind="spin", direction=[1,0,0], name="X")
    y = dict(kind="spin", direction=[0,1,0], name="Y")
    identity = dict(kind="onsite", matrices=[[[1,0],[0,1]]])
    for mode in ("high_field","local_product"):
        request = dict(model=dict(sites=[{}], field=[0,0,2]),
                       expansion=dict(kind=mode, order=3),
                       static_response=dict(A=x),
                       static_structure=dict(probes=[x,y,identity], momenta=[[0]]))
        out = glc.run(request)
        assert out.series("susceptibility_per_site").coefficients == pytest.approx([.25,0,0,0])
        response = out.static_response()
        assert response.kind == "field"
        assert response.susceptibility.coefficients == out.series("susceptibility_per_site").coefficients
        assert response.energy_second_derivative.coefficients[0] == pytest.approx(-.25)
        assert out.static_response(per="cell").energy_derivative.name == "energy_derivative_per_cell"
        with pytest.raises(ValueError, match="twist"):
            _ = response.stiffness
        with pytest.raises(ValueError, match="per"):
            out.static_response(per="bond")
        tensor = out["static_structure"]["momenta"][0]["tensor_series"][0]
        assert tensor[0][1] == pytest.approx([0,.25])
        assert tensor[1][0] == pytest.approx([0,-.25])
        assert out.series("static_structure_q0_probe2").coefficients == pytest.approx([0]*4)
        request["static_response"] = dict(kind="twist", A=x, a_power=1, B=identity, b_power=1)
        twist = glc.run(request)
        assert twist.series("stiffness_per_site").coefficients == pytest.approx([0,1,-.25,0])
        assert twist.static_response().stiffness.coefficients == twist.series("stiffness_per_site").coefficients
        with pytest.raises(ValueError, match="field"):
            _ = twist.static_response().susceptibility
        request["static_response"] = dict(B=identity)
        assert glc.run(request).series("energy_second_derivative_per_site").coefficients == pytest.approx([1,0,0,0])


def test_dimer_covariance_and_staggered_response():
    z = dict(kind="spin")
    field = dict(kind="spin",weights=[1,-1])
    cfg = ladder(0).request(order=3, static_response=dict(A=field),
                            static_structure=dict(probes=[z],momenta=[[0],[0,1],[.5,1]]),
                            limits=dict(max_states=1024))
    out = glc.run(cfg, threads=WORKERS)
    assert out.series("susceptibility_per_site").coefficients[:2] == pytest.approx([1,-2])
    assert out.series("static_structure_q0_probe0").coefficients == pytest.approx([0]*4,abs=1e-14)
    assert out.series("static_structure_q1_probe0").coefficients[:2] == pytest.approx([.5,-.5])
    assert out.series("static_structure_q2_probe0").coefficients[:2] == pytest.approx([.5,.5])
    row = next(t for t in out["static_structure"]["covariance"]
               if t["a"]==0 and t["b"]==1 and t["delta"]==[0,0,0])
    assert row["coefficients"][0] == pytest.approx([-.25,0])
    cfg["limits"]["compact_states"] = False
    full = glc.run(cfg,threads=1)
    for name in out.series_names:
        assert out.series(name).coefficients == pytest.approx(full.series(name).coefficients,abs=1e-13)



def test_complex_covariance_unequal_local_spaces():
    # Compare the compact, streamed Gram matrix to explicit probe vectors.
    # Both a nonzero mean and noncommuting probes matter for this comparison.
    model = glc.Model()
    a = model.add_local([[0, 0], [0, 2]], {
        "y": [[.2, -1j], [1j, .1]],
        "x": [[0, 1], [1, 0]],
    }, physical_spins=1)
    b = model.add_local([[0, 0, 0], [0, 3, 0], [0, 0, 5]], {
        "t": [[-.4, 1, .1j], [1, .3, .2], [-.1j, .2, -.1]],
    }, physical_spins=1)
    model.add_product(a, "y", b, "t", [0], .3)
    model.add_product(b, "t", a, "x", [1], -.7)
    probes = [dict(components=[dict(a=i, left=name)]) for i, name in
              [(0, "x"), (0, "y"), (1, "t")]]
    cfg = model.request(order=4, static_structure=dict(probes=probes, momenta=[[.17]]),
                        limits=dict(max_states=2048))
    fast = glc.run(cfg)
    cfg["limits"].update(compact_states=False, selection_rules=False, local_graphs=False)
    full = glc.run(cfg)
    def records(result):
        return {(r["a"], r["b"], tuple(r["delta"])): [complex(*c) for c in r["coefficients"]]
                for r in result["static_structure"]["covariance"]}
    x, y = records(fast), records(full)
    for i in range(3):
        for j in range(3):
            for d in (0, 1, -1, 100):
                assert fast.correlation(i,j,[d]) == pytest.approx(full.correlation(i,j,[d]),
                                                                  abs=2e-14, rel=2e-14)
    assert max(abs(c.imag) for cs in x.values() for c in cs) > .1
    assert any(any(delta) for a, b, delta in x)
    for key in x.keys() | y.keys():
        assert x.get(key, [0]*5) == pytest.approx(y.get(key, [0]*5), abs=2e-14, rel=2e-14)


def test_ising_reference_transverse_susceptibility():
    # -Sz Sz on a chain. Flipping one spin breaks two bonds at a cost of 1.
    # A transverse source has matrix element 1/2. Both frozen neighbors matter.
    cfg = dict(model=dict(sites=[{}], bonds=[dict(a=0,b=0,delta=[1],J=[[0,0,0],[0,0,0],[0,0,-1]])]),
               expansion=dict(kind="ising",reference_axes=[[0,0,1]],order=2),
               static_response=dict(A=dict(kind="spin",direction=[1,0,0])))
    out = glc.run(cfg)
    assert out.series("susceptibility_per_site").coefficients == pytest.approx([.5,0,0])
    cfg["static_response"]["a_power"] = 2
    with pytest.raises(ValueError):
        glc.run(cfg)
    cfg["expansion"].update(kind="high_temperature")
    with pytest.raises(ValueError):
        glc.run(cfg)


def test_bond_derivative_matches_energy():
    # With A=V the inserted field shifts lambda. This tests repeated and
    # distinct translated supports in the same linked subtraction.
    cfg = json.loads((Path(__file__).resolve().parents[1] /
                      "examples/native/tfim_chain.json").read_text())
    cfg["expansion"].update(order=6,excitations=False)
    cfg.pop("observable")
    e = glc.run(cfg).series("energy_per_site").coefficients
    cfg["expansion"]["order"]=4
    cfg["static_response"]=dict(A=dict(kind="bond",bond_indices=[0],tensor=cfg["model"]["bonds"][0]["J"]))
    out = glc.run(cfg)
    assert out.series("energy_derivative_per_site").coefficients == pytest.approx([(i+1)*e[i+1] for i in range(5)])
    assert out.series("energy_second_derivative_per_site").coefficients == pytest.approx([(i+1)*(i+2)*e[i+2] for i in range(5)])


def test_static_sites_agree_with_interactions():
    z = dict(kind="spin", weights=[1,-1])
    cfg = dict(
        model=dict(sites=[{},dict(position=[.5])],
            bonds=[dict(a=0,b=1,delta=[r],J=[[1,0,0],[0,1,0],[0,0,1]]) for r in (0,-1)]),
        expansion=dict(kind="ising",reference_axes=[[0,0,1],[0,0,-1]],order=3),
        static_response=dict(A=dict(kind="spin",direction=[1,0,0])),
        static_structure=dict(probes=[z],momenta=[[0],[.25],[1]]),
        limits=dict(max_states=2048))
    ref = glc.run(cfg)
    cfg["expansion"]["algorithm"]="sites"
    computed = glc.run(cfg,threads=WORKERS)
    for key in ref.series_names:
        assert ref.series(key).coefficients == pytest.approx(computed.series(key).coefficients)
    assert computed.series("susceptibility_per_site").coefficients[0] == pytest.approx(.5)
    assert computed.series("static_structure_q2_probe0").coefficients == pytest.approx([0]*4)
    cfg["static_structure"]["probes"]=[dict(kind="spin",direction=[1,0,0])]
    transverse = glc.run(cfg)
    cfg["expansion"]["algorithm"]="clusters"
    control = glc.run(cfg)
    assert transverse.correlation(0,1) == pytest.approx(control.correlation(0,1))
    cfg["expansion"]["algorithm"]="sites"
    del cfg["static_structure"]
    cfg["static_response"]["A"]=dict(kind="bond",bond_indices=[0],tensor=[[1,0,0],[0,0,0],[0,0,0]])
    with pytest.raises(ValueError,match="one endpoint"):
        glc.run(cfg)


def test_oriented_twist_and_contact():
    # Isotropic square-lattice Neel expansion with Jy=Jx. The x bonds run
    # in opposite directions in the two-sublattice cell.
    J=[[1,0,0],[0,1,0],[0,0,1]]
    bonds=[dict(a=0,b=1,delta=d,J=J) for d in ([0,0],[-1,-1],[0,-1],[-1,0])]
    twist=[[[0,0,a],[0,0,0],[-a,0,0]] for a in (1,-1)]
    A=dict(kind="bond",bond_indices=[0,1],tensors=twist)
    B=dict(kind="bond",bond_indices=[0,1],tensor=[[-1,0,0],[0,0,0],[0,0,-1]])
    cfg=dict(model=dict(dimension=2,sites=[{},{}],bonds=bonds),
        expansion=dict(kind="ising",algorithm="sites",reference_axes=[[0,0,1],[0,0,-1]],order=4),
        static_response=dict(kind="twist",A=A,B=B))
    ref=glc.run(cfg).series("stiffness_per_site").coefficients
    assert ref[:2] == pytest.approx([.25,1/12])
    A["tensors"]=twist[::-1]
    assert glc.run(cfg).series("stiffness_per_site").coefficients == pytest.approx(ref)
    cfg["limits"]=dict(max_local_workspace_bytes=1)
    with pytest.raises((ValueError,RuntimeError),match="workspace"):
        glc.run(cfg)


def test_isolated_triplet_pole(tmp_path):
    # Single weak link between neighboring spin-half dimers. DHF016 uses
    # twice the transverse spin sum per site, giving 4 times our Sz response.
    block = glc.Block()
    l = block.add_spin(.5)
    r = block.add_spin(.5,[.5])
    block.add_exchange(l, r, J=1)
    m = glc.Model()
    site = m.add_site(block)
    m.add_exchange(site[r], site[l], [1], 1)
    cfg = m.request(order=3, two_particle=True, probes=[dict(kind="spin")],
                    momenta=[[.5]], limits=dict(max_states=4096,threads=WORKERS))
    result = glc.run(cfg)
    path = tmp_path/"triplet.json"
    result.save(path)
    qs = [[.5], [.31], [0]]
    # Singlet, triplet and quintet are projectors, not individual box indices.
    point, = result.pair_spectrum([[.5]], cutoff=12, mesh=80, order=1)
    assert [(p.status, p.multiplicity) for p in point.poles] == [
        ("bound", 1), ("bound", 3), ("antibound", 5)]
    singlet, triplet = point.bound_states
    assert len(triplet.candidates) == 3
    assert triplet.weight("spin") == pytest.approx(point["response"]["groups"][1]["tensor"][0][0][0])
    assert sum(p.weight("spin") for p in point.poles) + point.continuum_weight("spin") == pytest.approx(
        point.total_weight("spin"))
    assert point.levels[2].multiplicity == 99
    assert point.continuum_weight("spin") == point.levels[2].weight("spin")

    # A mixed multiplet has one indivisible tensor, even when just one
    # member failed the convergence checks or met the continuum edge.
    point["candidates"].reverse()
    for partial in (False, True):
        candidate = triplet.candidates[1]
        if partial:
            point["candidates"].remove(candidate)
        else:
            candidate["status"] = "unresolved"
        mixed, = point.unresolved
        assert mixed.multiplicity == 3 and point.bound_states == (singlet,)
        assert mixed.weight("spin") == triplet.weight("spin")
        assert point.continuum_weight("spin") == point.levels[2].weight("spin")

    energy_only = dict(cfg)
    del energy_only["dynamics"]
    bare, = glc.run(energy_only).pair_spectrum([[.45]], cutoff=12, mesh=80, order=1)
    assert [p.multiplicity for p in bare.poles] == [1, 3, 5]

    tensors = glc.Result.load(path).pair_weight_series(qs)
    higher = glc.run(m.request(order=4, two_particle=True, probes=[dict(kind="spin")],
                               momenta=qs, limits=dict(max_states=4096)))
    for j,t in enumerate(tensors):
        assert (t["amplitude_order"],t["known_order"]) == (3,4)
        assert t.total_weight("spin").order == 4
        assert [z[0][0][0] for z in t["total_tensor_series"]] == pytest.approx(
            higher.series(f"two_particle_weight_q{j}_probe0").coefficients, abs=1e-13)
    if binary := os.environ.get("GLC_TEST_BINARY"):
        actual = subprocess.check_output([binary, "pair-weights", path, "--momenta", json.dumps(qs)])
        assert json.loads(actual) == tensors
    # A tiny real-space constant precludes the extension even when a
    # momentum-space form factor cancels to working precision.
    changed = result.to_dict()
    first = changed["two_particle"]["probes"][0]["transition_amplitudes"][0]
    first["coefficients"][0] = [1e-30,0]
    assert glc.Result(changed).pair_weight_series([[0]])[0]["known_order"] == 3
    s = glc.Result.load(path).pair_bound_series([[.5]],cutoff=9,mesh=32)[0]
    triplet, = (p for p in s["shells"][0]["poles"] if p["multiplicity"]==3)
    assert triplet["status"] == "bound"
    assert triplet["energy"] == pytest.approx([2,-.25,.15625,-.0234375])
    assert (triplet["vector_order"],triplet["amplitude_order"],triplet["tensor_order"]) == (2,3,4)
    assert [4*t[0][0][0] for t in triplet["tensor"]] == pytest.approx([0,0,.125,.0625,7/1536])

    channel = dict(mesh=64, relative_parity="even", flavor_exchange="antisymmetric")
    even = result.pair_bound_series([[.5]], cutoff=96, fixed_cutoff=True, **channel)[0]
    pole, = even["shells"][0]["poles"]
    assert pole["multiplicity"] == 3
    assert pole["splitting_order"] == 2
    assert pole["energy"] == pytest.approx([2,0,-.28125,.0625])
    assert pole["tensor_order"] == 5
    state, = even.bound_states
    assert (state.energy.order, state.weight("spin").order) == (3, 5)
    odd, = result.pair_bound_series([[.5]], relative_parity="odd", flavor_exchange="antisymmetric")
    partner, = odd.bound_states
    continuum = tensors[0].total_weight("spin") - state.weight("spin") - partner.weight("spin")
    assert continuum.order == 4
    assert continuum.coefficients == pytest.approx([
        t[0][0][0] - a[0][0][0] - b[0][0][0] for t, a, b in
        zip(tensors[0]["total_tensor_series"], pole["tensor"], triplet["tensor"])])
    assert 4*pole["tensor"][4][0][0][0] == pytest.approx(1/384)
    assert 4*pole["tensor"][5][0][0][0] == pytest.approx(.005642361111111111)
    automatic, = result.pair_bound_series([[.5]], **channel)
    assert not automatic["cutoff_limited"] and automatic["cutoff"] < 96
    candidate, = automatic["shells"][0]["poles"]
    assert candidate["multiplicity"] == pole["multiplicity"]
    assert candidate["energy"] == pytest.approx(pole["energy"])
    assert [t[0][0][0] for t in candidate["tensor"]] == pytest.approx(
        [t[0][0][0] for t in pole["tensor"]], abs=1e-9)
    with pytest.raises(ValueError,match="parity"):
        result.pair_bound_series([[.2]],cutoff=8,relative_parity="even")
    # A polarization-dependent dispersion invalidates the scalar free tail.
    changed = result.to_dict()
    for term in changed["hopping"]:
        if term["a"] == term["b"] == 0 and abs(term["delta"][0]) == 1:
            term["coefficients"][1][0] *= .5
    with pytest.raises(ValueError,match="flavor-independent"):
        glc.Result(changed).pair_bound_series([[.5]],cutoff=8,flavor_exchange="antisymmetric")


def test_joint_probe_solver_and_budget():
    cfg = ladder(.4).request(order=3, probes=[dict(kind="spin"),
        dict(kind="spin",direction=[1,0,0])],two_particle=True,momenta=[[.25]],
        observable=dict(kind="spin"),limits=dict(max_states=2048))
    fast=glc.run(cfg)
    cfg["limits"]["reuse_response"]=False
    ref=glc.run(cfg,threads=WORKERS)
    assert fast["response_solves"] < ref["response_solves"]
    assert fast["response_clusters"] == ref["response_clusters"]
    for name in ref.series_names:
        assert fast.series(name).coefficients == pytest.approx(ref.series(name).coefficients)
    def amplitudes(result):
        return {(i,t["a"],t["b"],tuple(t["delta"])):tuple(complex(*z) for z in t["coefficients"])
                for i,p in enumerate(result["dynamics"]["probes"]) for t in p["transition_amplitudes"]}
    actual,expected=amplitudes(fast),amplitudes(ref)
    for k in actual.keys()|expected.keys():
        assert actual.get(k,(0,)*4) == pytest.approx(expected.get(k,(0,)*4),abs=1e-13)
    cfg["limits"]["max_local_workspace_bytes"]=ref["largest_dense_workspace_estimate"]
    limited=glc.run(cfg,threads=WORKERS)
    assert limited["peak_batch_dense_workspace_estimate"]<=cfg["limits"]["max_local_workspace_bytes"]


def test_bridge_certificate():
    req = ladder(0).request(order=6,limits=dict(max_states=16384,require_vacuum_bridge=True))
    fast=glc.run(req)
    assert fast["vacuum_bridge_bound"] and fast["max_support_order"]==3
    assert fast["cluster_count"]==3
    req["limits"].update(selection_rules=False,require_vacuum_bridge=False)
    reference=glc.run(req)
    assert reference["cluster_count"]==6
    assert fast.series("energy_per_site").coefficients == pytest.approx(
        reference.series("energy_per_site").coefficients,abs=1e-13)
    req["limits"].update(require_vacuum_bridge=True,selection_rules=True)
    req["model"]["field"]=[0,0,.2]
    with pytest.raises(ValueError,match="bridge"):
        glc.run(req)
    req["model"].pop("field")
    req["expansion"]["excitations"]=True
    with pytest.raises(ValueError,match="bridge"):
        glc.run(req)
    req["expansion"]["excitations"]=False
    req["model"]["bonds"].append(dict(a=0,b=0,left_spin=0,right_spin=0,delta=[2],J=1))
    with pytest.raises(ValueError,match="bridge"):
        glc.run(req)
    # The zero bare mean of X is insufficient. The weak onsite term
    # polarizes the reference and a single use of the bond contributes.
    X=[[0,1],[1,0]]
    m=glc.Model()
    a=m.add_local([[0,0],[0,2]],{"X":X},v=X)
    m.add_product(a,"X",a,"X",[1])
    r=glc.run(m.request(order=3))
    assert not r["vacuum_bridge_bound"]
    assert r.series("energy_per_cell").coefficients[3] == pytest.approx(1.)
    with pytest.raises(ValueError,match="certified"):
        glc.run(m.request(order=23))


def conserved_chain(order, permutation=(0, 1, 2, 3), *, perturb=0., limits=None, **opts):
    cell = glc.unit_cell([1])
    spins = [cell.add_site([0]) for _ in range(4)]
    a, b, c, d = spins
    m = glc.model(cell, spin=.5)
    for u in (a, b):
        for v in (c, d):
            m.add_exchange(u, v, [0], 1 + (perturb if u == a and v == c else 0))
    weak = m.add_exchange(a, b, [0], 1)
    m.add_exchange(d, c, [1], 1)
    return glc.local_product(m, blocks=[[spins[i] for i in permutation]], order=order,
                             reference_exchanges={weak: 0}, limits=limits, **opts)


@pytest.mark.parametrize("permutation", [(0, 1, 2, 3), (0, 2, 1, 3)])
def test_conserved_onsite_restores_once_per_cell(permutation):
    result = conserved_chain(4, permutation, limits={"require_vacuum_bridge": True}).run()
    full = conserved_chain(4, permutation, limits={"conserved_onsite": False}).run()
    assert result["conserved_onsite_shifts"] == [{"block": 0, "first_order": .25}]
    assert result["input"]["model"]["sites"][0]["weak_bonds"]
    assert result["vacuum_bridge_bound"] and result["cluster_count"] == 2
    assert not full["vacuum_bridge_bound"] and full["cluster_count"] == 18
    assert result["largest_cluster_states"] < full["largest_cluster_states"]
    for name in ("energy_per_cell", "energy_per_site"):
        assert result.series(name).coefficients == pytest.approx(
            full.series(name).coefficients, abs=2e-14, rel=2e-14)
    assert result.series("energy_per_cell").coefficients[:2] == (-2., .25)
    assert result.series("energy_per_site").coefficients[:2] == (-.5, .0625)


def test_conserved_onsite_needs_exact_reference_and_local_symmetry():
    # A change smaller than common numerical tolerances still breaks the charge.
    r = conserved_chain(2, perturb=math.ulp(1.)).run()
    assert "conserved_onsite_shifts" not in r and not r["vacuum_bridge_bound"]
    gen = dict(generators=[dict(name="swap", local=[dict(constituent_map=[1, 0, 2, 3])])])
    r = conserved_chain(3, internal_symmetry=gen).run()
    assert r["internal_symmetry"]["status"] == "verified" and r["vacuum_bridge_bound"]
    with pytest.raises(ValueError, match="internal_symmetry"):
        conserved_chain(2, perturb=.01, internal_symmetry=gen).run()


@pytest.mark.parametrize("left,right", [("X", "X"), ("I", "X"), ("X", "I")])
def test_conserved_onsite_checks_both_translated_ends(left, right):
    # X x X is invariant under simultaneous Z conjugation only.
    m = glc.Model()
    a = m.add_local([[0, 0], [0, 1]], {"X": [[0, 1], [1, 0]], "I": [[1, 0], [0, 1]]},
                    v=[[.25, 0], [0, -.75]])
    m.add_product(a, left, a, right, [1])
    result = glc.run(m.request(order=3))
    assert "conserved_onsite_shifts" not in result
    assert result.series("energy_per_cell").coefficients[3] != 0


def test_conserved_onsite_grouped_terms_and_weak_breaking():
    def run(eps, separation):
        m = glc.Model()
        x = [[0, 1], [1, 0]]
        a = m.add_local([[0, 0], [0, 2]], {"X": x, "Z": [[1, 0], [0, -1]]},
                        v=[[1, 0], [0, 3]])
        m.add_product(a, "X", a, "Z", [1])
        m.add_product(a, "Z", a, "X", [-separation], -1)
        if eps:
            m.add_product(a, "X", a, "Z", [1], eps)
        return glc.run(m.request(order=2))

    assert run(0., 1)["conserved_onsite_shifts"][0]["first_order"] == 1.
    assert "conserved_onsite_shifts" not in run(2.**-100, 1)
    assert "conserved_onsite_shifts" not in run(0., 2)


def test_conserved_onsite_defect_and_static_response():
    # D changes the gap by -lambda. A sector-changing insertion must still
    # see the complete resolvent, including all powers of the altered gap.
    m = glc.Model()
    m.add_local([[0, 0], [0, 2]], {}, v=[[.25, 0], [0, -.75]], physical_spins=2)
    x = dict(kind="onsite", matrices=[[[0, 1], [1, 0]]], name="x")
    req = m.request(order=4, probes=[x], momenta=[[.23]], observable=x,
                    static_response=dict(A=x), static_structure=dict(probes=[x]))
    result = glc.run(req)
    full = glc.run(dict(req, limits={"conserved_onsite": False}))
    assert result["conserved_onsite_shifts"][0]["first_order"] == .25
    assert result.hopping[0, 0, (0, 0, 0)] == pytest.approx((2., -1., 0., 0., 0.))
    assert result.series("susceptibility_per_cell").coefficients == pytest.approx(
        (1., .5, .25, .125, .0625))
    for key in full.series_names:
        assert result.series(key).coefficients == pytest.approx(full.series(key).coefficients)
    assert result["dynamics"]["probes"] == full["dynamics"]["probes"]
    assert result["dynamics"]["momenta"] == full["dynamics"]["momenta"]
    assert result["response_clusters"] < full["response_clusters"]


@pytest.mark.parametrize("symmetry", [False, True])
def test_conserved_onsite_interacting_probes(symmetry):
    if symmetry and not glc.has_spglib:
        pytest.skip("requires spglib search")
    # X propagates within the vacuum charge, Y creates a localized defect.
    # Separate probe markers also exercise the spatial support map.
    m = glc.Model()
    x = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    a = m.add_local([[0, 0, 0], [0, 1, 0], [0, 0, 1]], {"X": x},
                    v=[[.25, 0, 0], [0, .25, 0], [0, 0, -.75]])
    m.add_product(a, "X", a, "X", [1], .25)
    mobile = dict(kind="onsite", name="X", matrices=[x])
    defect = dict(kind="onsite", name="Y", matrices=[[[0, 0, 1], [0, 0, 0], [1, 0, 0]]])
    z = dict(kind="onsite", name="Z", matrices=[[[1, 0, 0], [0, -1, 0], [0, 0, 0]]])
    req = m.request(order=4, probes=[mobile, defect], momenta=[[.23], [.5]], observable=z,
                    static_response=dict(A=defect), static_structure=dict(probes=[mobile, defect]),
                    limits={"reuse_response": False}, symmetry=symmetry)
    r = glc.run(req)
    full = glc.run(dict(req, limits={"reuse_response": False, "conserved_onsite": False}))
    assert r["conserved_onsite_shifts"][0]["first_order"] == .25
    assert r["cluster_count"] < full["cluster_count"]
    for key in full.series_names:
        assert r.series(key).coefficients == pytest.approx(
            full.series(key).coefficients, abs=2e-14, rel=2e-14)
    assert r.hopping == full.hopping
    assert r["dynamics"]["probes"] == full["dynamics"]["probes"]
    assert r["dynamics"]["momenta"] == full["dynamics"]["momenta"]


def test_conserved_onsite_partial_reduction_and_flavor_offsets():
    m = glc.Model()
    for i, v in enumerate(([[1, .25], [.25, 2]], [[.25, 0], [0, -.75]], [[.5, 0], [0, 2]])):
        m.add_local([[0, 0], [0, 2]], {}, position=[.25 * i], physical_spins=i + 1, v=v)
    r = glc.run(m.request(order=4, excitations=True))
    assert r["conserved_onsite_shifts"] == [
        {"block": 1, "first_order": .25}, {"block": 2, "first_order": .5}]
    assert r.series("energy_per_cell").coefficients[1] == 1.75
    assert r.series("energy_per_site").coefficients[1] == pytest.approx(1.75 / 6)
    assert r.hopping[1, 1, (0, 0, 0)][1] == -1.
    assert r.hopping[2, 2, (0, 0, 0)][1] == 1.5
    for setting in ("conserved_onsite", "selection_rules"):
        full = glc.run(m.request(order=4, excitations=True, limits={setting: False}))
        assert "conserved_onsite_shifts" not in full
        assert r.hopping == full.hopping
        assert r.series("energy_per_cell").coefficients == full.series("energy_per_cell").coefficients


def test_conserved_onsite_degenerate_retained_matrix():
    # D acts nontrivially within a two-dimensional excited eigenspace.
    m = glc.Model()
    m.add_local([[0, 0, 0], [0, 2, 0], [0, 0, 2]], {},
                v=[[.5, 0, 0], [0, 1, .25j], [0, -.25j, 3]])
    r = glc.run(m.request(order=3, excitations=True))
    full = glc.run(m.request(order=3, excitations=True, limits={"conserved_onsite": False}))
    assert r["conserved_onsite_shifts"][0]["first_order"] == .5
    assert r.hopping.keys() == full.hopping.keys()
    for key in full.hopping:
        assert r.hopping[key] == pytest.approx(full.hopping[key])
    assert abs(r.hopping[0, 1, (0, 0, 0)][1]) == pytest.approx(.25)


def test_conserved_onsite_thermal_trace_and_pair_fallback():
    m = glc.Model()
    m.add_local([[0, 0], [0, 2]], {}, v=[[.25, 0], [0, -.75]])
    t = glc.run(m.request(kind="high_temperature", order=3))
    assert "conserved_onsite_shifts" not in t
    assert t.series("energy_per_cell").coefficients[:2] == pytest.approx((.75, -.25))
    p = glc.run(m.request(order=2, two_particle=True))
    assert "conserved_onsite_shifts" not in p


def test_high_order_bridge_degree_is_not_support():
    m=glc.Model()
    a=m.add_local([[0,0],[0,2]],{"X":[[0,1],[1,0]]})
    m.add_product(a,"X",a,"X",[1])
    r=glc.run(m.request(order=23,limits=dict(max_states=4096,require_vacuum_bridge=True)))
    assert r["max_support_order"]==11
    coeff=r.series("energy_per_cell").coefficients
    # Binomial expansion of the uniform transverse Ising chain vacuum.
    b=1.
    for n in range(1,12):
        b*=(1.5-n)/n
        assert coeff[2*n]==pytest.approx(-b*b,abs=2e-13)
        assert coeff[2*n+1]==pytest.approx(0.,abs=2e-13)


def test_graph_permutation_reprojects_both_particle_axes():
    # Multiple orientations of the same polarized block bond. A complex onsite
    # probe checks the inverse permutation of a tagged vertex after embedding.
    block=glc.Block()
    l=block.add_spin(.5)
    r=block.add_spin(.5,[0,0,.3])
    block.add_exchange(l,r,J=1)
    m=glc.Model(2)
    b=m.add_site(block)
    for d in ([1,0],[0,1]):
        m.add_exchange(b[l],b[l],d,1)
        m.add_exchange(b[r],b[r],d,.8)
    cfg=m.request(order=2,two_particle=True,probes=[dict(kind="spin", direction=[1,1,0])],
                  momenta=[[.25,.125,.33]],limits=dict(max_states=1024,threads=WORKERS))
    fast=glc.run(cfg)
    assert fast["graph_reuse"]["hits"]>0
    assert fast["max_invariant_components"] > 1
    cfg["limits"].update(local_graphs=False, split_components=False)
    ref=glc.run(cfg,threads=1)
    assert ref["max_invariant_components"] == 0
    assert ref["graph_reuse"]["hits"]==0
    for key in fast.series_names:
        assert fast.series(key).coefficients==pytest.approx(ref.series(key).coefficients)
    def compare(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:
                compare(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            assert len(a)==len(b)
            for x,y in zip(a,b):
                compare(x,y)
        elif isinstance(a,float):
            assert a==pytest.approx(b,abs=2e-13)
        else:
            assert a==b
    for field in ("hopping","dynamics","two_particle"):
        x=fast.to_dict()[field]
        y=ref.to_dict()[field]
        if isinstance(x,dict):
            for key in ("workers","worker_threads","compact_solves","full_solves"):
                x.pop(key,None)
                y.pop(key,None)
        compare(x,y)


@pytest.mark.parametrize("order", [4, 5])
def test_restricted_vacuum_and_ordered_sources(order):
    # Excitation-number parity separates the Hamiltonian. A complex probe
    # changes parity, a diagonal one stays in the same component.
    model = glc.Model()
    a = model.add_local([[0, 0, 0], [0, 2, 0], [0, 0, 2]], {
        "x": [[0, 1, .5j], [1, 0, 0], [-.5j, 0, 0]],
        "y": [[0, .7j, -.6], [-.7j, 0, 0], [-.6, 0, 0]],
        "d": [[.2, 0, 0], [0, .8, .3], [0, .3, -.4]],
    }, physical_spins=1)
    model.add_product(a, "x", a, "y", [1], .8)
    model.add_product(a, "d", a, "d", [1], -.4)
    probes = [dict(components=[dict(a=0, left=name)]) for name in ("x", "d")]
    cfg = model.request(order=order, two_particle=True, momenta=[[.17]], probes=probes,
                        limits=dict(max_states=1000))
    fast = glc.run(cfg)
    assert fast["max_invariant_components"] >= 2
    cfg["limits"].update(compact_states=False, split_components=False)
    full = glc.run(cfg)
    assert set(fast.series_names) == set(full.series_names)
    for key in full.series_names:
        assert fast.series(key).coefficients == pytest.approx(
            full.series(key).coefficients, abs=2e-13, rel=2e-13)
    for field in ("dynamics", "two_particle"):
        def amplitudes(res):
            return {(i, json.dumps({k:v for k,v in t.items() if k != "coefficients"}, sort_keys=True)):
                    [complex(*z) for z in t["coefficients"]]
                    for i, probe in enumerate(res[field]["probes"])
                    for t in probe["transition_amplitudes"]}
        x, y = amplitudes(fast), amplitudes(full)
        assert max(abs(c) for series in x.values() for c in series) > .01
        zero = [0]*(order+1)
        for key in x.keys() | y.keys():
            assert x.get(key, zero) == pytest.approx(y.get(key, zero), abs=2e-13, rel=2e-13)


@pytest.mark.parametrize("order", [4, 5])
def test_single_source_reaches_the_vacuum(order):
    b = glc.Block()
    l, r = b.add_spin(.5), b.add_spin(.5, [.5])
    b.add_exchange(l, r, 1)
    m = glc.Model()
    d = m.add_site(b)
    m.add_exchange(d[r], d[l], [1], 1)
    cfg = m.request(order=order, probes=[dict(kind="spin")], momenta=[[.3]],
                    limits=dict(max_states=4096))
    filtered = glc.run(cfg)
    cfg["limits"]["selection_rules"] = False
    compact = glc.run(cfg)
    cfg["limits"].update(compact_states=False, split_components=False)
    full = glc.run(cfg)
    assert filtered["largest_cluster_states"] < compact["largest_cluster_states"]
    assert compact["largest_cluster_states"] < full["largest_cluster_states"]
    def amplitudes(result):
        return {(t["a"], t["b"], tuple(t["delta"])): [complex(*z) for z in t["coefficients"]]
                for t in result["dynamics"]["probes"][0]["transition_amplitudes"]}
    expected = amplitudes(full)
    for result in (filtered, compact):
        for key in full.series_names:
            assert result.series(key).coefficients == pytest.approx(
                full.series(key).coefficients, abs=2e-13, rel=2e-13)
        actual = amplitudes(result)
        zero = [0]*(order+1)
        for key in actual.keys() | expected.keys():
            assert actual.get(key, zero) == pytest.approx(
                expected.get(key, zero), abs=2e-13, rel=2e-13)


def test_rooted_support_limit_counts_one_marker():
    # A number-conserving chain with unit weight and an exact cosine band.
    m = glc.Model()
    a = m.add_local([[0, 0], [0, 2]], {
        "x": [[0, 1], [1, 0]], "y": [[0, -1j], [1j, 0]],
    }, physical_spins=1)
    for name in ("x", "y"):
        m.add_product(a, name, a, name, [1], .25)
    probe = dict(components=[dict(a=0, left="x")])
    cfg = m.request(order=19, probes=[probe], momenta=[[0]],
                    limits=dict(max_states=256, reuse_response=False))
    result = glc.run(cfg)
    assert result["max_support_order"] == 20
    assert result["bands"][0]["series"]["coefficients"] == pytest.approx([2, 1]+[0]*18)
    assert result.series("one_particle_weight_q0_probe0").coefficients == pytest.approx([1]+[0]*19)
    cfg["expansion"]["order"] = 20
    with pytest.raises(ValueError, match="19 for probes"):
        glc.run(cfg)
    cfg["limits"]["reuse_response"] = True
    joint = glc.run(cfg)
    assert joint["max_support_order"] == 20
    assert joint["bands"][0]["series"]["coefficients"] == pytest.approx([2, 1]+[0]*19)
    assert joint.series("one_particle_weight_q0_probe0").coefficients == pytest.approx([1]+[0]*20)
    cfg["expansion"]["order"] = 21
    with pytest.raises(ValueError, match="above 20"):
        glc.run(cfg)


def test_local_staggered_static_paths():
    field = dict(kind="spin", weights=[1, -1])
    cfg = ladder(0).request(order=3, static_response=dict(A=field, wavevector=[.5]),
                            limits=dict(max_states=1024))
    for settings in [{}, dict(local_graphs=False), dict(reuse_response=False),
                     dict(compact_states=False, reuse_response=False)]:
        cfg["limits"].update(settings)
        out = glc.run(cfg, threads=WORKERS)
        assert out["static_response"]["translation_parity"] == [1, 0, 0]
        assert out.series("susceptibility_per_site").coefficients == pytest.approx(
            [1, 2, 2.5, 1.75], abs=1e-13)
        assert out.series("energy_derivative_per_site").coefficients == pytest.approx([0]*4)
    cfg["static_response"]["wavevector"] = [.25]
    with pytest.raises(ValueError, match="half integer"):
        glc.run(cfg)
    cfg["static_response"]["wavevector"] = [1.5]
    cfg["limits"]["max_local_workspace_bytes"] = 16
    with pytest.raises((RuntimeError, ValueError), match="workspace"):
        glc.run(cfg)


def test_bridge_bound_keeps_cycles_and_separated_sources():
    dimer = glc.Block()
    l, r = dimer.add_spin(.5), dimer.add_spin(.5)
    dimer.add_exchange(l, r, 1)
    m = glc.Model(2)
    site = m.add_site(dimer)
    for delta in ([1,0], [0,1]):
        m.add_exchange(site[l], site[l], delta, 1)
        m.add_exchange(site[r], site[r], delta, 1)
    cfg = m.request(order=4, excitations=True,
                    static_response=dict(A=dict(kind="spin", weights=[1,-1]), wavevector=[.5,.5]),
                    limits=dict(max_states=4096, threads=WORKERS))
    fast = glc.run(cfg)
    assert fast["rejected_bridge_extensions"] > 0
    assert fast["static_calculation"]["rejected_bridge_extensions"] > 0
    assert fast.series("susceptibility_per_site").coefficients[:3] == pytest.approx([1,4,13])
    cfg["limits"].update(selection_rules=False, local_graphs=False)
    ref = glc.run(cfg)
    assert ref["pruned_bridge_clusters"] == ref["static_calculation"]["pruned_bridge_clusters"] == 0
    for key in ref.series_names:
        assert fast.series(key).coefficients == pytest.approx(ref.series(key).coefficients,abs=1e-12)
    def hopping(result):
        return {(t["a"], t["b"], tuple(t["delta"])): [complex(*z) for z in t["coefficients"]]
                for t in result["hopping"]}
    f, r = hopping(fast), hopping(ref)
    # Enlarging the support cannot feed new terms into lower powers.
    cfg["limits"]["local_graphs"] = True
    cfg["expansion"]["order"] = 5
    higher = glc.run(cfg)
    for term, coeffs in hopping(higher).items():
        assert coeffs[:4] == pytest.approx(r.get(term, [0]*5)[:4], abs=5e-16, rel=5e-16)
    for name in ("energy_per_site", "susceptibility_per_site"):
        assert higher.series(name).coefficients[:4] == ref.series(name).coefficients[:4]
    for key in f.keys() | r.keys():
        assert f.get(key, [0]*5) == pytest.approx(r.get(key, [0]*5), abs=1e-12)
    for point, reference in zip(fast.band_branches([[.5,.5],[.125,.42]]),
                                ref.band_branches([[.5,.5],[.125,.42]])):
        assert point["branches"][0]["energy"] == pytest.approx(
            reference["branches"][0]["energy"], abs=1e-12)
    cfg["limits"].update(selection_rules=True)
    cfg["expansion"]["order"] = 5
    plain = glc.run(cfg)
    cfg["limits"].update(local_graphs=True, worker_batch_size=11)
    grouped = glc.run(cfg)
    assert grouped["cluster_count"] > 128 and grouped["graph_reuse"]["hits"] > 0
    for key in plain.series_names:
        assert grouped.series(key).coefficients == pytest.approx(
            plain.series(key).coefficients, abs=1e-12)
    a, b = hopping(plain), hopping(grouped)
    for key in a.keys() | b.keys():
        assert a.get(key, [0]*6) == pytest.approx(b.get(key, [0]*6), abs=1e-12)
    cfg["expansion"].update(order=4, excitations=False)
    energy = glc.run(cfg)
    assert energy["cluster_count"] < fast["cluster_count"]
    assert energy.series("energy_per_site").coefficients == pytest.approx(
        ref.series("energy_per_site").coefficients, abs=1e-12)
    cfg["model"]["field"] = [0,0,.1]
    broken = glc.run(cfg)
    assert broken["pruned_bridge_clusters"] == 0
    assert broken["static_calculation"]["pruned_bridge_clusters"] == 0


def test_saved_local_metadata_validation():
    out = glc.run(ladder().request(order=2, probes=[dict(kind="spin")]))
    for mutate in [
        lambda r: r.update(physical_spins_per_cell=0),
        lambda r: r.update(blocks_per_cell=3),
        lambda r: r["local_frames"][0]["levels"].pop(),
        lambda r: r["local_frames"][0]["rotation"][0].pop(),
        lambda r: r["local_frames"][0].update(retained=[1, 1, 2]),
        lambda r: r["excitation_flavors"][0].update(local_level=1.5),
        lambda r: r["hopping"][0]["coefficients"].pop(),
        lambda r: r["dynamics"]["probes"][0]["components"][1].update(index=0),
    ]:
        bad = out.to_dict()
        mutate(bad)
        with pytest.raises((ValueError, RuntimeError)):
            glc.Result(bad).spectrum([[.5]], order=1)


def test_serial_worker_contract():
    cfg = ladder().request(order=2)
    if glc.has_openmp:
        assert glc.run(cfg, threads=2)["worker_threads"] in (1, 2)
    else:
        with pytest.raises(ValueError, match="OpenMP"):
            glc.run(cfg, threads=2)


@pytest.mark.parametrize("angle", [math.pi / 2, .411, -1.209])
def test_endpoint_phase_and_complex_source_invariance(angle):
    # Same physical local space represented by differently phased excited states.
    # The unrotated Hamiltonian is real while its y probe is purely imaginary.
    def solve(phi):
        z = complex(math.cos(phi), math.sin(phi))
        m = glc.Model()
        a = m.add_local([[0, 0], [0, 2]], {
            "x": [[0, z], [z.conjugate(), 0]],
            "y": [[0, -1j*z], [1j*z.conjugate(), 0]],
            "n": [[0, 0], [0, 1]],
        }, physical_spins=1)
        m.add_product(a, "x", a, "x", [1], .5)
        m.add_product(a, "x", a, "n", [1], .3)
        m.add_product(a, "n", a, "n", [1], -.17)
        probes = [dict(components=[dict(a=0, left=name)]) for name in ("y", "x")]
        return glc.run(m.request(order=4, two_particle=True, momenta=[[.16], [.38]],
                                 probes=probes, static_structure=dict(probes=probes),
                                 limits=dict(max_states=512)))
    original, rotated = solve(0.), solve(angle)
    assert set(original.series_names) == set(rotated.series_names)
    assert original.series("one_particle_weight_q0_probe0").coefficients[0] == pytest.approx(1.)
    assert original.series("two_particle_weight_q0_probe0").coefficients[2] > 0
    for name in original.series_names:
        assert original.series(name).coefficients == pytest.approx(
            rotated.series(name).coefficients, abs=3e-13, rel=3e-13)


def compare_local_coefficients(ref, other):
    """Compare named series and real-space kernels, allowing omitted zero rows."""
    assert set(other.series_names) == set(ref.series_names)
    for name in ref.series_names:
        assert ref["series"][name]["known_order"] == other["series"][name]["known_order"]
        assert other.series(name).coefficients == pytest.approx(
            ref.series(name).coefficients, abs=2e-13, rel=2e-13)

    def kernels(result):
        def rows(channel, entries):
            for row in entries:
                key = json.dumps({k: v for k, v in row.items() if k != "coefficients"},
                                 sort_keys=True)
                yield (channel, key), [complex(*z) for z in row["coefficients"]]
        yield from rows("hop", result.get("hopping", []))
        yield from rows("interaction", result.get("two_particle", {}).get("interaction", []))
        static = result.get("static_structure", {})
        yield from rows("covariance", static.get("covariance", []))
        for i, row in enumerate(static.get("means", [])):
            yield ("mean", i), [complex(*z) for z in row["coefficients"]]
        for name in ("dynamics", "two_particle"):
            for i, probe in enumerate(result.get(name, {}).get("probes", [])):
                yield from rows((name, i), probe["transition_amplitudes"])

    x, y = dict(kernels(ref)), dict(kernels(other))
    zeros = [0] * (ref["computed_order"] + 1)
    for key in x.keys() | y.keys():
        assert x.get(key, zeros) == pytest.approx(y.get(key, zeros), abs=2e-13, rel=2e-13), key


def multilevel_chain(energy, dim=3):
    # The bare pair (1,1) couples to (0,2). Higher levels are spectators.
    h0 = [[0]*dim for _ in range(dim)]
    for i in range(1, dim):
        h0[i][i] = [0, 1, energy][i] if i < 3 else i + 1
    x = [[0]*dim for _ in range(dim)]
    y = [[0]*dim for _ in range(dim)]
    x[0][1] = x[1][0] = 1
    y[1][2], y[2][1] = 1j, -1j
    m = glc.Model()
    a = m.add_local(h0, {"x": x, "y": y})
    m.add_product(a, "x", a, "y", [1], .17)
    m.add_product(a, "x", a, "x", [1], .21)
    probes = [dict(components=[dict(a=0, left=name)]) for name in ("x", "y")]
    return m.request(order=4, two_particle=True, probes=probes, momenta=[[.17]],
                     static_structure=dict(probes=probes), limits=dict(max_states=512))


def test_automatic_wave_storage_and_overrides(tmp_path):
    # Connected three-level chain with a complex coupling. Padding forces
    # tuple indexing on the largest supports without changing the dynamics.
    cfg = multilevel_chain(1.78, 16)
    cfg["expansion"]["order"] = 5
    cfg["limits"]["max_states"] = 2048
    default = glc.run(cfg)
    assert default["wave_storage"] == "auto"
    assert default["dense_wave_solves"] and default["sparse_wave_solves"]
    assert default["wave_workspace_switches"] == 0
    count = default["dense_wave_solves"] + default["sparse_wave_solves"]
    assert count == default["compact_solves"]
    assert "wave_storage" not in cfg["limits"]
    for mode in ("auto", "dense", "sparse"):
        actual = glc.run(cfg, wave_storage=mode, threads=WORKERS)
        compare_local_coefficients(default, actual)
        assert actual["wave_storage"] == mode
        assert actual["input"]["limits"]["wave_storage"] == mode
        assert actual["sparse_waves"] == bool(actual["sparse_wave_solves"])
        if mode == "auto":
            assert actual["sparse_wave_solves"] == default["sparse_wave_solves"]
        else:
            assert actual[mode + "_wave_solves"] == count
        assert actual["peak_batch_dense_workspace_estimate"] < 8 << 30
    for legacy in (True, False):
        cfg["limits"]["sparse_waves"] = legacy
        assert glc.run(cfg)["wave_storage"] == ("sparse" if legacy else "dense")
        path = tmp_path / "local.json"
        path.write_text(glc._dumps(cfg))
        for item in (cfg, path):
            result = glc.run(item, wave_storage="auto")
            assert result["wave_storage"] == "auto"
            assert "sparse_waves" not in result["input"]["limits"]
            assert result["sparse_wave_solves"] == default["sparse_wave_solves"]
        assert cfg["limits"]["sparse_waves"] is legacy


def test_closed_sector_sparse_waves():
    # The interaction preserves the particle number. Every active component
    # is contained in one retained sector, even on a very small support.
    m = glc.Model()
    a = m.add_local([[0, 0], [0, 1]], {"x": [[0, 1], [1, 0]], "y": [[0, -1j], [1j, 0]]})
    for q in ("x", "y"):
        m.add_product(a, q, a, q, [1], .16)
    cfg = m.request(order=8, two_particle=True, momenta=[[.21]])
    auto = glc.run(cfg)
    assert auto["dense_wave_solves"] and auto["sparse_wave_solves"]
    assert auto["largest_cluster_states"] < 96
    for mode in ("dense", "sparse"):
        compare_local_coefficients(auto, glc.run(cfg, wave_storage=mode))


def test_wave_storage_guardrails():
    model = ladder()
    cfg = model.request(order=2, excitations=True, wave_storage="auto")
    assert cfg["limits"]["wave_storage"] == "auto"
    r = glc.run(cfg)
    assert r["dense_wave_solves"] and not r["sparse_wave_solves"]
    for setting in ("compact_states", "reference_certificate", "split_components"):
        trial = model.request(order=3, excitations=True, limits={setting: False, "max_states": 512})
        r = glc.run(trial)
        assert r["dense_wave_solves"] and not r["sparse_wave_solves"]
        with pytest.raises(ValueError, match="sparse"):
            glc.run(trial, wave_storage="sparse")
    for request in [model.request(order=2), model.request(kind="high_temperature", order=2)]:
        result = glc.run(request)
        assert result["dense_wave_solves"] == result["sparse_wave_solves"] == 0
        with pytest.raises(ValueError, match="sparse"):
            glc.run(request, wave_storage="sparse")
    for limits in ({"wave_storage": "other"}, {"wave_storage": True},
                   {"sparse_waves": 1}, {"wave_storage": "dense", "sparse_waves": False}):
        with pytest.raises(ValueError, match="wave_storage|sparse_waves"):
            glc.run(dict(cfg, limits=limits))
    with pytest.raises(ValueError, match="wave_storage"):
        glc.run(cfg, wave_storage="other")
    with pytest.raises(ValueError, match="wave_storage"):
        model.request(order=2, wave_storage="dense", limits=dict(sparse_waves=True))


def test_auto_sparse_budget_retries_dense():
    cfg = multilevel_chain(1.78)
    del cfg["static_structure"]
    cfg["expansion"]["order"] = 5
    cfg["limits"]["max_states"] = 1024
    ref = glc.run(cfg, wave_storage="dense")
    original = glc.run(cfg)
    assert original["sparse_wave_solves"] > 0
    cfg["limits"]["max_local_workspace_bytes"] = ref["largest_dense_workspace_estimate"]
    with pytest.raises((ValueError, RuntimeError), match="workspace"):
        glc.run(cfg, wave_storage="sparse")
    actual = glc.run(cfg)
    assert actual["wave_workspace_switches"] > 0
    assert actual["sparse_wave_solves"] < original["sparse_wave_solves"]
    assert actual["peak_batch_dense_workspace_estimate"] <= cfg["limits"]["max_local_workspace_bytes"]
    compare_local_coefficients(ref, actual)
    cfg["limits"]["max_local_workspace_bytes"] = 1
    with pytest.raises((ValueError, RuntimeError), match="workspace"):
        glc.run(cfg)


@pytest.mark.skipif(not glc.has_openmp, reason="requires worker pool")
def test_auto_wave_workspace_shared_between_workers():
    b = glc.Block()
    a = b.add_spin(.5, [0, 0, 0])
    c = b.add_spin(.5, [0, 0, .5])
    b.add_exchange(a, c, 1.)
    m = glc.Model(2)
    v = m.add_site(b)
    for disp in ([0, 1], [1, 0]):
        m.add_exchange(v[c], v[a], disp,
                       [[.36, .09, 0], [-.12, .27, .08], [.04, .05, .43]])
    cfg = m.request(order=3, probes=[dict(kind="spin", direction=u)
                                    for u in ([1, 0, 0], [0, 1, 0])],
                    momenta=[[.3, .4, 1]], limits=dict(max_states=4096, local_graphs=False))
    dense = glc.run(cfg, threads=1, wave_storage="dense")
    auto = glc.run(cfg, threads=1)
    peak = auto["peak_batch_dense_workspace_estimate"]
    assert auto["dense_wave_solves"] and auto["sparse_wave_solves"]
    for cap in (peak, 2 * peak):
        cfg["limits"]["max_local_workspace_bytes"] = cap
        parallel = glc.run(cfg, threads=WORKERS)
        assert parallel["peak_batch_dense_workspace_estimate"] <= cap
        for key in ("dense_wave_solves", "sparse_wave_solves"):
            assert parallel[key] == auto[key]
        compare_local_coefficients(dense, parallel)


def test_auto_dense_budget_retries_sparse():
    b = glc.Block()
    a = [b.add_spin(.5, xy) for xy in [[0, 0], [.5, 0], [.5, .5], [0, .5]]]
    for i in range(4):
        b.add_exchange(a[i], a[(i + 1) % 4], 1)
    m = glc.Model()
    v = m.add_site(b)
    m.add_exchange(v[a[1]], v[a[0]], [1], .3)
    p = [dict(kind="spin", direction=d) for d in [[0, 1, 0], [1, 0, 0]]]
    cfg = m.request(order=2, probes=p, momenta=[[.17, .21]], limits=dict(max_states=4096))
    ref = glc.run(cfg)
    assert ref["sparse_wave_solves"] == 0
    cap = glc.run(cfg, wave_storage="sparse")["largest_dense_workspace_estimate"]
    cfg["limits"]["max_local_workspace_bytes"] = cap
    with pytest.raises((RuntimeError, ValueError), match="workspace"):
        glc.run(cfg, wave_storage="dense")
    actual = glc.run(cfg)
    assert actual["wave_workspace_switches"] == actual["sparse_wave_solves"] > 0
    assert actual["peak_batch_dense_workspace_estimate"] <= cap
    compare_local_coefficients(ref, actual)


@pytest.mark.parametrize("sparse", [False, True])
def test_discrete_sums_and_large_product_index(sparse):
    cfg = multilevel_chain(1.78)
    cfg["limits"].update(compact_states=False, split_components=False)
    ref = glc.run(cfg)
    assert ref["full_solves"] and ref["largest_cluster_states"] == 3**5
    for dim in (3, 16):
        # The padded product 16**5 exceeds 32 * max_states. Its reachable
        # subspace is unchanged, forcing the tuple and streamed-source paths.
        cfg = multilevel_chain(1.78, dim)
        cfg["limits"].update(sparse_waves=sparse)
        other = glc.run(cfg, threads=WORKERS)
        assert other["energy_sum_certificates"] == other["compact_solves"] > 0
        assert other["full_solves"] == 0 and other["removed_source_rows"] > 0
        assert other["static_calculation"]["removed_source_rows"] > 0
        compare_local_coefficients(ref, other)
    cfg["limits"].update(sparse_waves=False, reference_certificate=False)
    with pytest.raises(RuntimeError, match="exhaustive local product"):
        glc.run(cfg)


@pytest.mark.parametrize("energy", [2., 2. + 1e-13, 2. + 5e-12])
def test_discrete_sums_never_certify_a_near_pole(energy):
    cfg = multilevel_chain(energy)
    if energy < 2. + 2e-13:
        with pytest.raises(RuntimeError, match="resonance in sector 2"):
            glc.run(cfg)
    else:
        # Inside the conservative certificate margin but above the pole tolerance.
        assert glc.run(cfg)["full_solves"] > 0
    cfg["limits"].update(sparse_waves=True)
    with pytest.raises(ValueError, match="certified local state separation"):
        glc.run(cfg)


@pytest.mark.parametrize("order", [0, 3, 4, 5])
def test_static_insertions_and_contact_term(order):
    b = glc.Block()
    a, c = b.add_spin(.5, [0, 0]), b.add_spin(.5, [0, .5])
    b.add_exchange(a, c, 1)
    m = glc.Model(1, field=[0, 0, .3])
    v = m.add_site(b)
    m.add_exchange(v[c], v[a], [1], .4)
    x = dict(kind="spin", direction=[1, 0, 0], weights=[1, -1])
    y = dict(kind="spin", direction=[0, 1, 0], weights=[1, -1])
    contact = dict(kind="onsite", matrices=[[[0, 0, 0, 0], [0, .5, -.5, 0],
                                            [0, -.5, .5, 0], [0, 0, 0, 0]]])
    cfg = m.request(order=order, static_response=dict(kind="twist", A=x, B=contact),
                    static_structure=dict(probes=[x, y]), momenta=[[.17], [.5]],
                    limits=dict(max_states=8192))
    compact = glc.run(cfg)
    # The contact is a singlet projector. The two transverse denominators
    # are 1 +/- h, with one dimer per two physical spins.
    assert compact.series("stiffness_per_site").coefficients[0] == pytest.approx(
        .5 - 1 / (1 - .3**2))
    if order >= 3:
        assert compact["static_calculation"]["removed_source_rows"] > 0
    cfg["limits"].update(selection_rules=False)
    half = glc.run(cfg)
    assert half["static_calculation"]["removed_source_rows"] == 0
    cfg["limits"].update(compact_states=False)
    full = glc.run(cfg)
    compare_local_coefficients(full, half)
    compare_local_coefficients(full, compact)


def test_mixed_blocks_and_complex_bonds():
    m = glc.Model()
    a = m.add_local([[0, 0], [0, 1]], {"x": [[0, 1], [1, 0]], "n": [[0, 0], [0, 1]]})
    b = m.add_local([[0, 0, 0], [0, 1.37, 0], [0, 0, 1.78]],
                    {"y": [[0, 1j, .2], [-1j, 0, .1j], [.2, -.1j, .3]]})
    m.add_product(a, "x", b, "y", [0], .21)
    m.add_product(b, "y", a, "x", [1], .16)
    m.add_product(b, "y", a, "n", [1], .07)
    probes = [dict(components=[dict(a=0, left="x"), dict(a=1, left="y")])]
    cfg = m.request(order=4, two_particle=True, probes=probes, momenta=[[.26]],
                    static_structure=dict(probes=probes),
                    limits=dict(sparse_waves=True, max_states=1024))
    compact = glc.run(cfg)
    cfg["limits"].update(compact_states=False, sparse_waves=False, split_components=False)
    full = glc.run(cfg)
    assert compact["energy_sum_certificates"] > 0
    compare_local_coefficients(full, compact)


def test_anisotropic_plaquette_sparse_wave():
    b = glc.Block()
    a = [b.add_spin(.5, xy) for xy in [[0, 0], [.5, 0], [.5, .5], [0, .5]]]
    for i in range(4):
        b.add_exchange(a[i], a[(i + 1) % 4], 1)
    m = glc.Model()
    v = m.add_site(b)
    m.add_exchange(v[a[1]], v[a[0]], [1],
                   [[.4, .13, .22], [-.17, .29, .11], [-.02, .01, .34]])
    probes = [dict(kind="spin", direction=d) for d in ([0, 1, 0], [1, 0, 0])]
    cfg = m.request(order=2, excitations=True, probes=probes, momenta=[[.17, .21]],
                    limits=dict(max_states=4096, sparse_waves=True))
    sparse = glc.run(cfg)
    cfg["limits"].update(sparse_waves=False, compact_states=False, split_components=False)
    full = glc.run(cfg)
    assert sparse["largest_cluster_states"] < full["largest_cluster_states"] == 16**3
    compare_local_coefficients(full, sparse)


@pytest.mark.parametrize("order", [0, 3, 4, 5])
@pytest.mark.parametrize("complex_bond", [False, True])
def test_sparse_wave_complex_probe_and_nondiagonal_vacuum(order, complex_bond):
    model = glc.Model()
    a = model.add_local([[0, 0], [0, 2]], {
        "x": [[0, 1], [1, 0]], "y": [[0, -1j], [1j, 0]],
        "n": [[0, 0], [0, 1]],
    }, physical_spins=1)
    for l, r, c in [("x","x",.5),("x","n",-.37),("n","n",.2)]:
        model.add_product(a, l, a, r, [1], c)
    if complex_bond:
        model.add_product(a, "x", a, "y", [1], .13)
        model.add_product(a, "y", a, "n", [1], -.1)
    probes = [dict(components=[dict(a=0,left=name)]) for name in ("x","y","n")]
    probes.append(dict(components=[dict(a=0,left="y",b=0,right="x",delta=[1])]))
    cfg = model.request(order=order, momenta=[[.19], [.5]], two_particle=True,
                        probes=probes, observable=probes[2], limits=dict(max_states=512))
    ref = glc.run(cfg, wave_storage="dense")
    cfg["limits"].update(sparse_waves=True,threads=WORKERS)
    new = glc.run(cfg)
    assert new["sparse_waves"] and not ref["sparse_waves"]
    compare_local_coefficients(ref, new)
    if order >= 3:
        assert ref["largest_cluster_states"] > 8
    for key in ("dynamics", "two_particle"):
        assert max(abs(z[1]) for p in new[key]["probes"] for t in p["transition_amplitudes"]
                   for z in t["coefficients"]) >= .5


def test_sparse_waves_imaginary_hopping():
    m=glc.Model()
    a=m.add_local([[0,0],[0,1]], {"x":[[0,1],[1,0]],"y":[[0,-1j],[1j,0]]})
    m.add_product(a,"x",a,"y",[1],.1)
    cfg=m.request(order=3, excitations=True, limits=dict(sparse_waves=True))
    sparse = glc.run(cfg)
    cfg["limits"]["sparse_waves"] = False
    dense = glc.run(cfg)
    assert sparse["hopping"] == dense["hopping"]


def test_sparse_waves_reject_unsupported_modes():
    for option in ("split_components","compact_states","reference_certificate"):
        cfg=ladder().request(order=2,excitations=True,limits={option:False,"sparse_waves":True})
        with pytest.raises(ValueError, match="sparse_waves"):
            glc.run(cfg)
    with pytest.raises(ValueError,match="sparse_waves"):
        glc.run(ladder().request(order=3,limits=dict(sparse_waves=True)))
    cfg=ladder().request(order=3,two_particle=True,limits=dict(
        sparse_waves=True,max_local_workspace_bytes=1))
    with pytest.raises((RuntimeError,ValueError),match="workspace"):
        glc.run(cfg)

def test_four_inequivalent_constituent_couplings():
    """Independent 16-state matrix test of all four anisotropic endpoint pairs."""
    np = pytest.importorskip("numpy")
    spin = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]],
                     [[1, 0], [0, -1]]]) / 2
    # The first constituent varies fastest within a block. In the
    # two-block product below the first block is the outer Kronecker index.
    sites = [[np.kron(np.eye(2), a) for a in spin],
             [np.kron(a, np.eye(2)) for a in spin]]
    dimer = sum(a @ b for a, b in zip(*sites))
    rng = np.random.default_rng(11)
    links = rng.normal(size=(2, 2, 3, 3))
    v = sum(links[i, j, a, b] * np.kron(sites[i][a], sites[j][b])
            for i, j, a, b in np.ndindex(links.shape))
    block = glc.Block()
    ids = [block.add_spin(.5, [x]) for x in (0., .125)]
    block.add_exchange(*ids, J=1)

    def model(cell, reverse):
        m = glc.Model()
        l = m.add_site(block)
        r = l if cell else m.add_site(block, position=[.5])
        for i, j in np.ndindex((2, 2)):
            t = links[i, j]
            if reverse:
                m.add_exchange(r[ids[j]], l[ids[i]], [-cell], t.T.tolist())
            else:
                m.add_exchange(l[ids[i]], r[ids[j]], [cell], t.tolist())
        return m

    def check(x, y):
        np.testing.assert_allclose(x, y, atol=1e-13, rtol=1e-13)

    for reverse in [False, True]:
        result = glc.run(model(2, reverse).request(order=2, two_particle=True,
                                                   limits={"max_states": 512}))
        rot = np.asarray(result["local_frames"][0]["rotation"])
        u = rot[..., 0] + 1j * rot[..., 1]
        check(u.conj().T @ dimer @ u, np.diag([-.75, .25, .25, .25]))
        w = np.kron(u, u)
        exact = w.conj().T @ v @ w
        # One link per cell. A singlet requires the same link at both
        # insertions, with two triplets at energy 2 in the intermediate state.
        tt = [4*i+j for i in range(1, 4) for j in range(1, 4)]
        check(result.series("energy_per_cell").coefficients,
              [-.75, 0, -np.linalg.norm(exact[tt, 0])**2 / 2])
        hop = np.zeros((3, 3), complex)
        for item in result["hopping"]:
            if item["delta"][0] == 2:
                hop[item["a"], item["b"]] = complex(*item["coefficients"][1])
        check(hop, exact[4::4, 1:4])
        pairs = result["two_particle"]
        labels = {i: 3*p["a"] + p["b"] for i, p in enumerate(pairs["pair_types"])
                  if p["relative"][0] == 2}
        assert sorted(labels.values()) == list(range(9))
        interaction = np.zeros((9, 9), complex)
        for item in pairs["interaction"]:
            if (item["displacement"][0] == 0 and item["row"] in labels
                    and item["column"] in labels):
                interaction[labels[item["row"]], labels[item["column"]]] = (
                    complex(*item["coefficients"][1]))
        check(interaction, exact[np.ix_(tt, tt)])

    # With both dimers in the cell and no link to another cell the
    # thermodynamic log Z per cell is exactly the 16-state log trace.
    h = v + np.kron(dimer, np.eye(4)) + np.kron(np.eye(4), dimer)
    energies = np.linalg.eigvalsh(h)
    z = [sum((-energies)**n) / math.factorial(n) for n in range(7)]
    logz = [math.log(z[0])]
    for n in range(1, 7):
        logz.append((z[n] - sum(k*logz[k]*z[n-k] for k in range(1, n))/n) / z[0])
    thermal = glc.run(model(0, False).request(kind="high_temperature", order=6))
    check(thermal.series("log_partition_per_cell").coefficients, logz)


def test_grouped_spin_symmetry_probes_and_dynamics():
    # A non-scalar perturbation connects sectors of an SU(2) reference.
    # Compare physical series, allowing the nine bare excitations to rotate.
    cell = glc.unit_cell([1])
    a, b, c = [cell.add_site([x]) for x in (0, .25, .5)]
    model = glc.model(cell, spin=1)
    for left, right in [(a, b), (b, c), (c, a)]:
        model.add_exchange(left, right, [0], 1)
    model.add_exchange(c, a, [1], [[.2, .1, 0], [-.1, .14, .08], [0, 0, .12]])
    q = [[.25]]
    calc = glc.local_product(model, blocks=[[a, b, c]], order=1)
    calc.add_excitations(momenta=q, evaluate_at=.1)
    probes = {"sx": glc.spin([1, 0, 0]), "sy": glc.spin([0, 1, 0])}
    calc.add_dynamical_structure_factor(probes)
    calc.add_static_structure_factor(probes, momenta=q)
    calc.add_static_response(glc.spin([0, 0, 1], weights={a: 1, b: -1, c: 0}))
    fast = calc.run()
    f = fast["local_frames"][0]
    assert f["coupled_spins"][0] == [1, 1, 0]
    assert f["total_spin"].count(1) == 9
    assert f["magnetic_number"].count(0) == 7
    assert f["quantization_axis"] == [0, 0, 1]
    plain = glc.run(dict(calc.request(), limits=dict(selection_rules=False)))
    assert plain["local_frames"][0]["total_spin"] == []
    assert set(fast.series_names) == set(plain.series_names)
    for key in fast.series_names:
        assert fast.series(key).coefficients == pytest.approx(plain.series(key).coefficients,
                                                             abs=2e-13, rel=2e-13)
    for case, key in [("dynamics", "total_tensor_series"), ("static_structure", "tensor_series")]:
        def entries(result):
            for order in result[case]["momenta"][0][key]:
                for row in order:
                    for z in row:
                        yield complex(*z)
        assert list(entries(fast)) == pytest.approx(list(entries(plain)), abs=2e-13)


@pytest.mark.parametrize("kind", ["su2", "axial", "tilted", "discrete"])
def test_local_reference_symmetry_spectra(kind):
    cell = glc.unit_cell([1])
    a = cell.add_site([0])
    b = cell.add_site([.5])
    if kind == "su2":
        # A four-constituent block with mixing between repeated irreps.
        c = cell.add_site([.25])
        d = cell.add_site([.75])
        model = glc.model(cell, spin=.5)
        model.add_exchange(a, b, [0], 1)
        model.add_exchange(b, c, [0], .625)
        model.add_exchange(c, d, [0], .8)
        sites = [a, b, c, d]
    else:
        model = glc.model(cell, spin=.5)
        sites = [a, b]
        j = [[1, 0, 0], [0, 1, 0], [0, 0, 1.5]]
        if kind == "discrete":
            j[0][0] = 1.25
        elif kind == "tilted":
            j = [[1.125 if i == k else .125 for k in range(3)] for i in range(3)]
        model.add_exchange(a, b, [0], j)
    model.add_exchange(b, a, [1], [[.2, .1, 0], [-.1, .14, .08], [0, 0, .12]])
    calc = glc.local_product(model, blocks=[sites], order=2)
    if kind == "su2":
        calc.add_excitations(momenta=[[.17]], evaluate_at=.35)
    else:
        calc.add_two_particle(momenta=[[.17]], evaluate_at=.35)
    calc.add_dynamical_structure_factor({"y": glc.spin([0, 1, 0])})
    fast = calc.run()
    raw = glc.run(dict(calc.request(), limits=dict(selection_rules=False)))
    f = fast["local_frames"][0]
    if kind == "su2":
        assert f["coupled_spins"][0] == [.5, None, None, 0]
    elif kind == "discrete":
        assert f["magnetic_number"] == []
        assert set(f["involutions"]) == {"spin_flip", "swap_0_1"}
        assert set(f["parity"]) == {-1, 1}
    else:
        assert sorted(f["magnetic_number"]) == [-1, 0, 0, 1]
        axis = [1 / math.sqrt(3)] * 3 if kind == "tilted" else [0, 0, 1]
        assert f["quantization_axis"] == pytest.approx(axis)
    for key in fast.series_names:
        assert fast.series(key).coefficients == pytest.approx(raw.series(key).coefficients,
                                                             abs=2e-13, rel=2e-13)
    assert fast["dynamics"]["momenta"][0]["energies"] == pytest.approx(
        raw["dynamics"]["momenta"][0]["energies"], abs=2e-13)
