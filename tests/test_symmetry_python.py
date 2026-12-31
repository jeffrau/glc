"""Point-group reuse against the unchanged translation-only calculation."""
import copy
from fractions import Fraction
import json
import os
from pathlib import Path
import runpy
import subprocess
import pytest
import glc

np = pytest.importorskip("numpy")
automatic = pytest.mark.skipif(not glc.has_spglib, reason="requires spglib search")
WORKERS = 2 if glc.has_openmp else 1

def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)

def table(entries):
    # Sparse representations can omit a key whose entire series vanishes.
    result = {json.dumps({k: v for k, v in e.items() if k != "coefficients"}, sort_keys=True):
              np.asarray(e["coefficients"]) for e in entries}
    assert len(result) == len(entries), "duplicate sparse key"
    return result


def labelled_pairs(block):
    # Pair indices are local to one sparse representation. An extra
    # roundoff row can renumber the rest of the table.
    labels = block["pair_types"]
    assert len({json.dumps(v, sort_keys=True) for v in labels}) == len(labels)

    def labelled(entries, keys):
        rows = []
        for entry in entries:
            row = dict(entry)
            for key in keys:
                assert type(row[key]) is int and 0 <= row[key] < len(labels)
                row[key] = labels[row[key]]
            rows.append(row)
        return rows

    return dict(block, interaction=labelled(block["interaction"], ("row", "column")),
                probes=[dict(probe, transition_amplitudes=labelled(
                    probe["transition_amplitudes"], ("row",))) for probe in block.get("probes", [])])


def test_sparse_pair_comparison_checks_physical_rows():
    x, y = (dict(a=0, b=1, relative=[i, 0, 0]) for i in (0, 1))
    entry = dict(row=0, column=0, displacement=[0, 0, 0], coefficients=[[1, 0]])
    block = dict(pair_types=[x], interaction=[entry])
    shifted = dict(pair_types=[y, x], interaction=[
        dict(entry, coefficients=[[1e-35, 0]]), dict(entry, row=1, column=1)])
    a = labelled_pairs(block)["interaction"]
    compare_table(a, labelled_pairs(shifted)["interaction"])
    for bad in (dict(entry, row=1, column=1, coefficients=[[1, 1e-8]]),
                dict(entry, row=1, column=0), dict(entry, displacement=[1, 0, 0])):
        with pytest.raises(AssertionError):
            compare_table(a, labelled_pairs(dict(shifted, interaction=[bad]))["interaction"])
    with pytest.raises(AssertionError):
        compare_table(a, [])

def compare_table(a,b):
    x,y=table(a),table(b)
    for key in set(x)|set(y):
        close(x.get(key,0),y.get(key,0))

def compare(a,b):
    assert a["computed_order"]==b["computed_order"]
    assert set(a["series"])==set(b["series"])
    for key,s in a["series"].items():
        other=b["series"][key]
        assert s["known_order"]==other["known_order"]
        close(s["coefficients"],other["coefficients"])
    if "hopping" in a:
        compare_table(a["hopping"],b["hopping"])
        for x,y in zip(a["bands"],b["bands"],strict=True):
            close(x["energies"],y["energies"])
    if "static_structure" in a:
        q,r=a["static_structure"],b["static_structure"]
        compare_table(q["covariance"],r["covariance"])
        for key in ("means","correlations"):
            for x,y in zip(q.get(key,[]),r.get(key,[]),strict=True):
                assert x["known_order"]==y["known_order"]
                close(x["coefficients"],y["coefficients"])
        for x,y in zip(q["momenta"],r["momenta"],strict=True):
            close(x["tensor_series"],y["tensor_series"])
    for channel in ("dynamics","two_particle"):
        if channel not in a:
            continue
        q,r=a[channel],b[channel]
        if channel=="two_particle":
            q, r = labelled_pairs(q), labelled_pairs(r)
            compare_table(q["interaction"],r["interaction"])
        for x,y in zip(q.get("probes",[]),r.get("probes",[]),strict=True):
            compare_table(x["transition_amplitudes"],y["transition_amplitudes"])
        for x,y in zip(q.get("momenta",[]),r.get("momenta",[]),strict=True):
            close(x["total_tensor_series"],y["total_tensor_series"])
            # A band at an exact degeneracy has no individual invariant residue.
            if "degenerate_groups" in x:
                close([p["summed_tensor"] for p in x["degenerate_groups"]],
                      [p["summed_tensor"] for p in y["degenerate_groups"]])

def check(cfg,n=3,*,reuse=True):
    a=glc.run(cfg,order=n,threads=WORKERS)
    b=glc.run(cfg,order=n,symmetry=False,threads=1)
    compare(a,b)
    if reuse:
        assert any(x["clusters_reused"] for x in a["symmetry"]["passes"].values())
    return a,b

def signed(anti=True):
    return dict(enabled=True,action="signed_permutations",antiunitary=anti,probes="covariant")

def model(name):
    cfg=glc.load_example(name)
    cfg["symmetry"]=signed()
    return cfg

def local(cfg):
    cfg=copy.deepcopy(cfg)
    if cfg["expansion"]["kind"]=="high_field":
        cfg["expansion"]["kind"]="local_product"
    for s in cfg["model"]["sites"]:
        s["kind"]="spin"
    for b in cfg["model"]["bonds"]:
        b.update(left_spin=0,right_spin=0)
    cfg["limits"]={"max_states":4096}
    cfg["expansion"].pop("algorithm",None)
    return cfg

def exchange_xy(spin=.5):
    m=glc.Model(2, field=[0,0,3])
    v=m.add_spin(spin)
    j=np.array([[1,.375,0],[-.375,1,0],[0,0,0]])
    m.add_exchange(v,v,[1,0],j)
    m.add_exchange(v,v,[0,1],j.T)
    sym=dict(enabled=True,action="explicit",antiunitary=True,require_reduction=True,
             generators=[dict(name="swap-K",rotation=[[0,1,0],[1,0,0],[0,0,1]],
                           spin=np.diag([1,-1,1]),antiunitary=True)])
    return m.request(order=3,excitations=True,momenta=[[.25,0],[-.25,0]],
                     symmetry=sym,limits=dict(max_states=4096))
def ordinary(cfg):
    cfg=copy.deepcopy(cfg)
    cfg["expansion"]["kind"]="high_field"
    cfg["model"].pop("products")
    for s in cfg["model"]["sites"]:s.pop("kind")
    for b in cfg["model"]["bonds"]:
        b.pop("left_spin");b.pop("right_spin")
        b["delta"]=(b["delta"]+[0,0])[:3]
    return cfg

def check_high_field_orbits(cfg, order, *, reuse=True):
    """Compare orbit growth, post-enumeration reuse and no symmetries."""
    reduced, direct = check(cfg, order, reuse=False)
    if reuse:
        assert reduced["symmetry"]["clusters_reused"] > 0
    legacy = copy.deepcopy(cfg)
    legacy.setdefault("limits", {})["high_field_orbits"] = False
    expanded = glc.run(legacy, order=order, threads=WORKERS)
    compare(reduced, expanded)
    assert expanded["cluster_orbits"] == direct["cluster_orbits"] == 0
    assert "shared_response_weights" not in direct
    assert reduced["cluster_limit_counts"] == "orbit representatives"
    assert "shared_response_weights" not in reduced
    for key in ("cluster_count", "clusters_pruned"):
        assert reduced[key] == expanded[key] == direct[key]
    assert reduced["symmetry"]["clusters_reused"] == expanded["symmetry"]["clusters_reused"]
    assert reduced["cluster_count"] - reduced["clusters_pruned"] == (
        reduced["cluster_orbits"] - reduced["cluster_orbits_pruned"] +
        reduced["symmetry"]["clusters_reused"])
    assert reduced.get("topological_graphs") == expanded.get("topological_graphs")
    if "dynamics" in reduced:
        for other in (expanded, direct):
            for x, y in zip(reduced["dynamics"]["momenta"], other["dynamics"]["momenta"],
                            strict=True):
                close(x["energies"], y["energies"])
                if len(x["energies"]) == 1:
                    close(x["band_tensors"], y["band_tensors"])
    return reduced, expanded


@automatic
@pytest.mark.parametrize("arithmetic", ["floating", "quad"] if glc.has_quad else ["floating"])
def test_shared_response_with_permuted_sites(arithmetic):
    cfg = glc.load_example("tfim_chain_dynamics")
    cfg["model"]["dimension"] = 2
    cfg["model"]["bonds"].append(dict(cfg["model"]["bonds"][0], delta=[0,1,0]))
    cfg["expansion"].update(arithmetic=arithmetic, momenta=[[.13,.27],[-.19,.11]])
    cfg["symmetry"] = dict(enabled=True)
    cfg["limits"].update(worker_batch_size=2, kernel_cache_bytes=1024)
    # Several successive cluster sizes must subtract images after their
    # representative's finite solve has left the batch and the cache.
    reduced, r = check_high_field_orbits(cfg, 5)
    reused = r["symmetry"]["passes"]["ground"]["clusters_reused"]
    assert r["shared_response_weights"] == reused > 20
    if WORKERS > 1:
        assert r["kernel_batching"]["nonempty_batches"] > 1
        assert r["kernel_batching"]["largest_kernel_batch"] <= 2
    assert reduced["cluster_orbits_pruned"] == reduced["clusters_pruned"] == 1
    assert len(r["dynamics"]["probes"]) == 3
    cfg["limits"]["kernel_cache_bytes"] = 0
    cfg["limits"]["high_field_orbits"] = False
    serial = glc.run(cfg, order=5, threads=1)
    cfg["limits"]["high_field_orbits"] = True
    orbit_serial = glc.run(cfg, order=5, threads=1)
    for key in ("hopping", "bands", "series"):
        assert reduced[key] == orbit_serial[key]
    assert reduced["dynamics"] == dict(orbit_serial["dynamics"], worker_threads=WORKERS)
    for key in ("hopping", "bands", "series"):
        assert r[key] == serial[key]
    assert r["dynamics"]["worker_threads"] == WORKERS
    assert serial["dynamics"]["worker_threads"] == 1
    assert r["dynamics"] == dict(serial["dynamics"], worker_threads=WORKERS)


@pytest.mark.parametrize("anti", [False, True])
def test_probe_action_prevents_sharing_even_when_hopping_matches(anti):
    # The two exchanges are related by a quarter turn or an antiunitary
    # interchange of x and y. The transformed hopping alone is identical.
    m = glc.model(glc.unit_cell([1,0],[0,1]), field=[0,0,3])
    a = m.add_spin(.5)
    m.add_exchange(a,a,[1,0],[[1,0,0],[0,.375,0],[0,0,.15]])
    m.add_exchange(a,a,[0,1],[[.375,0,0],[0,1,0],[0,0,.15]])
    swap = [[0,1,0],[1,0,0],[0,0,1]]
    spin = swap if anti else [[0,-1,0],[1,0,0],[0,0,1]]
    sym = dict(enabled=True, action="explicit", antiunitary=anti, probes="covariant",
               generators=[dict(rotation=swap, spin=spin, antiunitary=anti)])
    c = glc.high_field(m, order=4, symmetry=sym)
    c.add_excitations(momenta=[[.13,.27]], evaluate_at=.15)
    _, hops = check_high_field_orbits(c.request(), 4)
    assert hops["shared_response_weights"] == hops["symmetry"]["clusters_reused"] > 0
    c.add_dynamical_structure_factor({"x":glc.spin([1,0,0])})
    _, r = check_high_field_orbits(c.request(), 4)
    assert r["symmetry"]["passes"]["ground"]["added_probe_components"] == 1
    assert r.get("shared_response_weights", 0) < r["symmetry"]["clusters_reused"]
    compare_table(hops["hopping"], r["hopping"])


def test_antiunitary_response_uses_both_storage_paths():
    cfg = ordinary(exchange_xy())
    cfg["symmetry"]["probes"] = "covariant"
    cfg["dynamics"] = dict(probes=[dict(kind="spin", name=name, direction=v)
                                   for name, v in zip("xyz", np.eye(3))])
    _, r = check_high_field_orbits(cfg, 4)
    # Complex hopping on a single link changes under conjugation. Larger
    # weights also include exactly invariant matrices that can be shared.
    assert 0 < r["shared_response_weights"] < r["symmetry"]["clusters_reused"]


@pytest.mark.parametrize("spin",[.5,1,1.5,2])
def test_antiunitary_only(spin):
    cfg=exchange_xy(spin)
    a,_=check(cfg)
    b,_=check(ordinary(cfg))
    for run in (a,b):
        close([x["energies"][0] for x in run["bands"]],[3+2.75*spin,3+1.25*spin])
        x=next(t for t in run["hopping"] if t["delta"]==[1,0,0])
        close(x["coefficients"][1:],[ [spin,-.375*spin], [0,0],[0,0] ])
    if spin>=1:
        m=ordinary(cfg)
        m["expansion"]["two_particle"]=True
        check(m,2)
        m["expansion"].pop("two_particle")
        m["expansion"]["excitation_levels"]="all"
        m["dynamics"]=dict(probes=[dict(kind="spin",direction=[1,0,0])])
        for enabled in (True, False):
            with pytest.raises(RuntimeError, match="resonance"):
                glc.run(m, order=2, symmetry=enabled)
        # Put the entire one-particle multiplet below two single excitations.
        e = [0] + [3 + .125*(n-1) - 3*n for n in range(1, int(2*spin)+1)]
        m["model"]["sites"][0]["onsite"] = np.diag(e).tolist()
        check(m,2)

@pytest.mark.parametrize("pair", [False, True])
def test_topological_graph_budget_and_worker_order(pair):
    cfg = glc.load_example("tfim_square")
    cfg["symmetry"] = dict(enabled=False)
    cfg["expansion"].update(order=4, two_particle=pair)
    cfg["limits"] = dict(selection_rules=False, excitation_graphs=False)
    control = glc.run(cfg, threads=1)
    assert "topological_graphs" not in control
    del cfg["limits"]["excitation_graphs"]
    graph_key = "pair" if pair else "excitation"
    for budget in (0, 1, 12000, 1 << 24):
        cfg["limits"]["kernel_cache_bytes"] = budget
        cfg["limits"]["worker_batch_size"] = 1
        a = glc.run(cfg, threads=1)
        cfg["limits"]["worker_batch_size"] = 7
        b = glc.run(cfg, threads=WORKERS)
        compare(a, control)
        assert a["hopping"] == b["hopping"]
        assert a["series"] == b["series"]
        if pair:
            assert a["two_particle"]["interaction"] == b["two_particle"]["interaction"]
        if budget == 0:
            assert "topological_graphs" not in a and "topological_graphs" not in b
            continue
        stats = a["topological_graphs"][graph_key]
        assert stats == b["topological_graphs"][graph_key]
        assert stats["peak_estimated_bytes"] <= budget
        assert stats["solves"] + stats["reused"] == stats["requests"] == 118
        if budget == 1:
            assert stats["entries"] == stats["reused"] == 0
        elif budget == 12000:
            assert 0 < stats["reused"] < 110
        else:
            assert stats["solves"] == 8


@automatic
@pytest.mark.parametrize("pair", [False, True])
def test_topological_probe_graphs_after_spin_symmetry(pair):
    cfg = glc.load_example("tfim_square")
    cfg["expansion"].update(order=3, two_particle=pair)
    cfg["limits"] = dict(selection_rules=False)
    cfg["dynamics"] = dict(probes=[
        dict(kind="bond", bond_indices=[0, 1], tensor=np.diag([1, -1, 0]).tolist()),
        dict(kind="spin", direction=[0, 0, 1])])
    cfg["symmetry"] = spin_space()
    fast = glc.run(cfg, threads=WORKERS)
    stage = "pair" if pair else "rooted"
    assert fast["symmetry"]["passes"][stage]["clusters_reused"] > 0
    assert fast["topological_graphs"][stage]["reused"] > 0
    cfg["limits"]["excitation_graphs"] = False
    ref = glc.run(cfg, symmetry=False, threads=1)
    compare(fast, ref)
    if pair:
        a, b = [r.pair_spectrum([[.17, .21]], cutoff=6, at=.13, mesh=12,
                                frequencies=[1.7, 3.8, 4.1], eta=.07)[0]["response"]
                for r in (fast, ref)]
        close(a["structure_factor"], b["structure_factor"])
        assert np.linalg.norm(a["structure_factor"]) > 1e-5
        assert a["sum_rule_residual"] < 1e-12


def test_topological_graphs_with_antiunitary_images():
    cfg = ordinary(exchange_xy(1))
    cfg["expansion"].update(two_particle=True)
    fast = glc.run(cfg, threads=WORKERS)
    assert fast["symmetry"]["passes"]["pair"]["clusters_reused"] > 0
    assert fast["topological_graphs"]["pair"]["reused"] > 0
    cfg["limits"]["excitation_graphs"] = False
    compare(fast, glc.run(cfg, threads=1, symmetry=False))


def test_topological_graphs_distinct_sublattice_probes():
    cfg = glc.load_example("kitaev_111")
    cfg["symmetry"] = dict(enabled=False)
    cfg["expansion"].update(order=3, two_particle=True)
    cfg["dynamics"] = dict(probes=[dict(kind="spin", direction=[0, 0, 1]),
                                   dict(kind="spin", direction=[0, 0, 1], weights=[1, 0])])
    r = glc.run(cfg, threads=WORKERS)
    stats = r["topological_graphs"]["pair"]
    # Each bond label fixes one neighbour. The two different sets of
    # probe columns fix the basis atom, so every embedding is unique.
    assert stats["solves"] == stats["requests"] == 25
    assert stats["entries"] == stats["peak_estimated_bytes"] == 0
    cfg["dynamics"]["probes"].pop()
    same_probes = glc.run(cfg, threads=WORKERS)
    assert same_probes["topological_graphs"]["pair"]["reused"] > 0
    cfg.setdefault("limits", {})["excitation_graphs"] = False
    compare(same_probes, glc.run(cfg, threads=1))


def test_topological_graph_equivalence_arbitrary_cells():
    # Two unrelated embeddings of the same operator problem in a skew cell.
    # Reversing the sorting order of the endpoints also moves a double.
    rng = np.random.default_rng(7152)
    g = np.eye(3) + .03*rng.standard_normal((2, 3, 3))
    exchange = rng.normal(size=(3, 3)).tolist()
    sites = [dict(twice_spin=1+i%2, position=rng.random(3).tolist(), g=g[i%2].tolist())
             for i in range(4)]
    cfg = dict(model=dict(name="arbitrary", dimension=3, field=[.3, -.4, 2], sites=sites,
                          lattice=[[1, .2, .3], [.1, 1, -.3], [.4, .2, 1]],
                          bonds=[dict(a=0, b=1, delta=[1, 0, -1], J=exchange),
                                 dict(a=2, b=3, delta=[-1, 1, 0], J=copy.deepcopy(exchange))]),
               expansion=dict(kind="high_field", order=3, two_particle=True,
                              evaluate_at=.07, momenta=[[.19, -.27, .31]]),
               limits=dict(max_states=512), symmetry=dict(enabled=False))
    for change in ("none", "exchange", "field", "probe"):
        trial = copy.deepcopy(cfg)
        if change == "exchange":
            trial["model"]["bonds"][1]["J"][2][2] += 1e-10
        if change == "field":
            trial["model"]["sites"][3]["g"][1][2] += .01
        if change == "probe":
            trial["dynamics"] = dict(probes=[dict(kind="spin", direction=[.2, .4, .1],
                                                  weights=[1, 2, 3, 4])])
        fast = glc.run(trial, threads=WORKERS)
        trial["limits"]["excitation_graphs"] = False
        ref = glc.run(trial, threads=1)
        compare(fast, ref)
        stats = fast["topological_graphs"]["pair"]
        assert stats["reused"] == (1 if change == "none" else 0)


def test_bad_generators():
    cfg=exchange_xy()
    s=cfg["symmetry"]
    for update,reason in [
        (dict(spin=np.eye(3).tolist()),"spin_rotation"),
        (dict(rotation=np.eye(3,dtype=int).tolist()),"perturbation"),
        (dict(translation=[.5,0,0]),"site_mapping"),
        (dict(rotation=[[0,1,0],[0,1,0],[0,0,1]]),"lattice_rotation")]:
        bad=copy.deepcopy(cfg)
        bad["symmetry"]["generators"][0].update(update)
        with pytest.raises(ValueError,match=reason):
            glc.run(bad)
    s["antiunitary"]=False
    with pytest.raises(ValueError,match="antiunitary_disabled"):
        glc.symmetry(cfg)
    glc.run(cfg,order=2,symmetry=False)
    s["antiunitary"]=True
    s["max_operations"]=1
    with pytest.raises((ValueError,RuntimeError),match="max_operations"):
        glc.run(cfg)
    s.pop("max_operations")
    s["max_bytes"]=16
    with pytest.raises((ValueError,RuntimeError),match="max_bytes"):
        glc.run(cfg)

@automatic
def test_kitaev_groups_and_cross_backend():
    m=model("kitaev_111")
    answers=[]
    for cfg in (m,local(m)):
        for settings,count in [(dict(enabled=True,action="fixed"),2),(signed(False),6),(signed(),12)]:
            cfg["symmetry"]=settings
            assert glc.symmetry(cfg)["verified_operations"]==count
        a,_=check(cfg,6)
        answers.append(a)
        assert a["symmetry"]["verified_operations"]==12
    close(*[x.series("energy_per_site").coefficients for x in answers])
    compare_table(*[x["hopping"] for x in answers])

@automatic
@pytest.mark.parametrize("as_local",[False,True])
def test_kitaev_dynamical_structure_factor(as_local,tmp_path):
    cfg=model("kitaev_111_dynamics")
    if as_local:
        cfg=local(cfg)
    probes=cfg["dynamics"]["probes"]
    probes[1]["direction"]=[0,2,0]
    probes.append(copy.deepcopy(probes[0]))
    probes[-1].update(name="dependent",direction=[2,0,0])
    qs=[[.137,-.241],[.25,.125]]
    cfg["expansion"]["momenta"]=qs
    cfg["static_structure"]=dict(probes=probes,momenta=qs)
    a,b=check(cfg,4)
    assert a["symmetry"]["passes"]["static"]["clusters_reused"]
    assert glc.symmetry(cfg)["passes"]["static"]["verified_operations"]==12
    p=tmp_path/"response.json"
    a.save(p)
    x,y=(r.spectrum(qs,at=.2)[0] for r in [glc.Result.load(p),b])
    close(x["band_tensors"],y["band_tensors"])
    assert abs(x["total_tensor_series"][0][0][1][1])>.01
    cfg.pop("static_structure")
    cfg["dynamics"]["probes"]=probes[:1]
    assert glc.symmetry(cfg)["verified_operations"]==12
    cfg["symmetry"]["probes"]="invariant"
    assert glc.symmetry(cfg)["verified_operations"]<12

@automatic
@pytest.mark.parametrize("pair",[True,False])
@pytest.mark.parametrize("share",[True,False])
def test_rooted_kitaev_bonds(pair,share):
    cfg=model("kitaev_111_bond_dynamics")
    cfg["limits"].update(max_states=4096,reuse_response=share)
    cfg["expansion"].update(two_particle=pair,momenta=[[.13,.21]])
    a,b=check(cfg)
    assert a["symmetry"]["passes"]["pair" if pair and share else "rooted"]["clusters_reused"]
    if pair:
        close(*[r.pair_weight_series([[.13,.21]])[0]["total_tensor_series"] for r in (a,b)])

@automatic
def test_frequency_resolved_pair_structure_factor(tmp_path):
    cfg=model("tfim_chain_bond_dynamics")
    cfg["expansion"]["two_particle"]=True
    a,b=check(cfg,4)
    file=tmp_path/"pair.json"
    a.save(file)
    x,y=[run.pair_spectrum([[.217]],cutoff=6,at=.13,mesh=12,
                          frequencies=[1.7,3.8,4.1],eta=.07)[0]["response"]
         for run in (glc.Result.load(file),b)]
    close(x["structure_factor"],y["structure_factor"])
    assert np.linalg.norm(x["structure_factor"])>1e-5
    assert x["sum_rule_residual"]<1e-12

def rotated_chain():
    # Half-cell translation exchanges a conventional and a complex local
    # basis. Its square is a full translation with a trivial sector action.
    rng=np.random.default_rng(7031)
    u=np.eye(3,dtype=complex)
    u[0,0]=np.exp(.37j)
    u[1:,1:]=np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)))[0]
    h=np.diag([0,1,1])
    ops={}
    for k,name in enumerate(["x","y"],1):
        x=np.zeros((3,3))
        x[k,0]=x[0,k]=1
        ops[name]=x
    other={k:u@v@u.conj().T for k,v in ops.items()}
    m=glc.Model(1)
    a=m.add_local(h,ops,physical_spins=1)
    b=m.add_local(h,other,position=[.5],physical_spins=1)
    for k in ops:
        m.add_product(a,k,b,k,[0])
        m.add_product(b,k,a,k,[1],.25)
        m.add_product(b,k,a,k,[1],.75)
    probes=[dict(kind="onsite",name=k,matrices=[ops[k],other[k]]) for k in ops]
    g=dict(rotation=np.diag([1,-1,1]),translation=[.5,0,0],
           local=[dict(U=u),dict(U=u.conj().T)])
    sym=dict(enabled=True,action="explicit",generators=[g],require_reduction=True)
    return m.request(order=3,two_particle=True,probes=probes,momenta=[[.234]],
                     limits=dict(max_states=2000),symmetry=sym,
                     static_structure=dict(probes=probes,momenta=[[.3]]))

@pytest.mark.parametrize("arithmetic", ["floating", "quad"] if glc.has_quad else ["floating"])
def test_flavor_rotation_and_pair_reanchoring(arithmetic):
    cfg=rotated_chain()
    cfg["expansion"]["arithmetic"] = arithmetic
    report=glc.symmetry(cfg)
    assert report["verified_operations"]==2
    assert report["operations"][1]["basis_shift"]==[[0,0,0],[1,0,0]]
    assert report["passes"]["static"]["verified_operations"]==2
    a,b=check(cfg)
    assert a["symmetry"]["passes"]["local"]["clusters_reused"]>0
    assert a["symmetry"]["passes"]["static"]["clusters_reused"]>0
    close(*[r.pair_weight_series([[.213]])[0]["total_tensor_series"] for r in (a,b)])
    cfg["limits"].update(compact_states=False,local_graphs=False,split_components=False,
                         selection_rules=False,reuse_response=False)
    compare(a,glc.run(cfg,symmetry=False))
    check(cfg,2)
    cfg["symmetry"]["generators"][0]["local"][0]["U"][0][0]=0
    with pytest.raises(ValueError,match="unitarity"):
        glc.symmetry(cfg)

def rung_lattice(spin=.5,d=2):
    rung=glc.Block()
    a=rung.add_spin(spin,[0,0,-.25])
    b=rung.add_spin(spin,[0,0,.25])
    rung.add_exchange(a,b,1)
    m=glc.Model(d)
    site=m.add_site(rung)
    for shift in np.eye(d,dtype=int):
        for i in (a,b):
            for j in (a,b):
                m.add_exchange(site[i],site[j],shift,1 if i==j else .4)
    return m

@automatic
@pytest.mark.parametrize("spin",[.5,1])
def test_block_derivative_covariance_and_sparse(spin):
    probes=[dict(kind="spin",direction=d) for d in np.eye(3)]
    cfg=rung_lattice(spin).request(order=3,excitations=True,probes=probes,
             momenta=[[.14,.21,1],[0,0,0]],limits=dict(max_states=50000),
             static_response=dict(A=dict(kind="spin",weights=[1,-1]),wavevector=[.5,.5]),
             static_structure=dict(probes=probes,momenta=[[.14,.21,1]]),
             symmetry=dict(enabled=True,action="axial",antiunitary=True,probes="covariant"))
    a,b=check(cfg,3)
    assert a["symmetry"]["passes"]["static"]["clusters_reused"]>0
    assert glc.symmetry(cfg)["passes"]["static"]["distinct_lattice_maps"]==8
    cfg["limits"].update(sparse_waves=True)
    compare(a,glc.run(cfg))
    cfg["limits"].update(sparse_waves=False,local_graphs=False,worker_batch_size=1)
    compare(a,glc.run(cfg))
    # The full trace dimension is (2S+1)^(2(n+1)) on n edges.
    n=3 if spin==.5 else 2
    cfg=rung_lattice(spin).request(kind="high_temperature",order=n,
              symmetry=True,limits=dict(max_states=1024))
    check(cfg,n)

@automatic
def test_ladder_and_markers():
    m=rung_lattice(d=1)
    cfg=m.request(order=4,excitations=True,momenta=[[.5,0,1],[0,0,0]],
        probes=[dict(kind="spin")],symmetry=True,limits=dict(max_states=2048))
    a,b=check(cfg,4,reuse=False)
    close(a.series("energy_per_site").coefficients,[-.375,0,-.0675,-.04725,-.02548125])
    close(a.series("one_particle_weight_q0_probe0").coefficients[0],.5)
    close(a.series("one_particle_weight_q1_probe0").coefficients[0],0)
    assert glc.symmetry(cfg)["internal_actions"]>glc.symmetry(cfg)["verified_operations"]
    # Zero-cost marker on a bond, paired with its reversed physical image.
    components=[dict(a=0,b=0,delta=[1],left="S0.z",right="S0.z")]
    cfg=m.request(order=3,two_particle=True,probes=[dict(kind="components",components=components)],
                  symmetry=True,limits=dict(max_states=4096))
    check(cfg,3)
    cfg["symmetry"]=dict(enabled=True,action="explicit",generators=[
        dict(rotation=[[0,0,1],[0,1,0],[1,0,0]])])
    with pytest.raises(ValueError,match="translation_subspace"):
        glc.run(cfg)

def test_invalid_covering_and_reference_split():
    m=rung_lattice()
    cfg=m.request(order=2,symmetry=dict(enabled=True,action="explicit",generators=[
        dict(rotation=np.eye(3,dtype=int),translation=[.5,0,0])]))
    with pytest.raises(ValueError,match="site_mapping"):
        glc.run(cfg)
    # Exchange the ferromagnetic compass axes. The x-polarized expansion
    # breaks this operation even though the full exchange is invariant.
    cfg=model("heisenberg_compass_square")
    rotation=[[0,-1,0],[1,0,0],[0,0,1]]
    cfg["symmetry"]=dict(enabled=True,action="explicit",
                         generators=[dict(rotation=rotation,spin=rotation)])
    with pytest.raises(ValueError,match="perturbation|reference_vacuum"):
        glc.run(cfg,order=2,threads=1)
    cfg["model"]["field"]=[0,0,3]
    cfg["expansion"]=dict(kind="high_field",excitations=True,order=3)
    cfg.pop("observable")
    check(cfg)
    cfg["model"]["bonds"][0]["J"][1][2]=.001
    with pytest.raises(ValueError,match="exchange_tensor"):
        glc.run(cfg,threads=WORKERS)

@automatic
@pytest.mark.parametrize("name,n",[
    ("heisenberg_square",6),("pyrochlore_anisotropic",3),
    ("heisenberg_kitaev_honeycomb",4),("neel_square",6),("neel_square_sites",6),
    ("heisenberg_compass_square",6),("diamond_j1j2_neel",3)])
def test_spin_driver_variants(name,n):
    cfg=model(name)
    if name=="neel_square":
        # The default shares topologies. Exercise spatial reuse independently.
        auto,_=check(cfg,n,reuse=False)
        assert auto["algorithm"]=="abstract_graphs"
        graphs=auto["abstract_graphs"]
        assert 0 < graphs["topologies"] < graphs["embeddings"]
        sites=copy.deepcopy(cfg)
        sites["expansion"]["algorithm"]="sites"
        a,_=check(sites,n)
        assert a["algorithm"]=="sites"
        compare(auto,a)
    else:
        a,_=check(cfg,n,reuse=name!="diamond_j1j2_neel")
    if name=="heisenberg_compass_square":
        assert a["symmetry"]["verified_operations"]==4
    cfg.setdefault("limits",{}).update(thermal_orbits=False,site_orbits=False,
        site_graphs=False,high_field_graphs=False,thermal_graphs=False,
        kernel_cache_bytes=0,selection_rules=False)
    check(cfg,min(n,4),reuse=False)

@automatic
def test_clipped_levels_and_static_sites():
    cfg=model("heisenberg_compass_square_spin_one")
    cfg.pop("observable",None)
    cfg["model"]["sites"][0]["spin"] = 4
    cfg["limits"].update(site_level_bound=True,require_site_certificate=True)
    a,b=check(cfg,4)
    assert a["site_level_bound"]["max_indexed_level"]<8
    cfg["limits"].update(site_level_bound=False,require_site_certificate=False)
    compare(a,glc.run(cfg,order=4,symmetry=False,threads=1))
    cfg=model("neel_square_sites")
    staggered=dict(kind="spin",direction=[0,0,1],weights=[1,-1])
    cfg["static_response"]=dict(A=staggered,B=staggered,b_power=1)
    cfg["static_structure"]=dict(probes=[staggered],momenta=[[.2,.4]])
    check(cfg,4)

@automatic
def test_cli_report_and_switch(tmp_path):
    if "GLC_TEST_BINARY" not in os.environ:
        pytest.skip("no CLI")
    path=tmp_path/"model.json"
    cfg=model("kitaev_111_dynamics")
    path.write_text(json.dumps(glc.native_input(cfg)))
    binary=os.environ["GLC_TEST_BINARY"]
    report=json.loads(subprocess.check_output([binary,"symmetry",path]))
    assert report["verified_operations"]==12
    ref=json.loads(subprocess.check_output([binary,"run",path,"--no-symmetry","--order","3"]))
    assert not ref["symmetry"]["enabled"]
    compare(glc.run(cfg,order=3),ref)


@automatic
@pytest.mark.parametrize("name", glc.example_names())
@pytest.mark.parametrize("action", ["signed_permutations", "spin_space"])
def test_packaged_examples(name, action):
    cfg = model(name)
    cfg["symmetry"]["action"] = action
    if cfg["expansion"].get("algorithm") == "rectangles":
        with pytest.raises(ValueError, match="rectangles"):
            glc.run(cfg, order=2, threads=1)
        # The same input still works with the ordinary interaction-cluster algorithm.
        cfg["expansion"]["algorithm"] = "clusters"
    check(cfg, 2, reuse=False)


@automatic
def test_dimer_bound_state():
    # The two mirrored probe placements need the dimer interchange sign.
    block = glc.Block()
    left = block.add_spin(.5)
    right = block.add_spin(.5, [.5])
    block.add_exchange(left, right, J=1)
    m = glc.Model()
    d = m.add_site(block)
    m.add_exchange(d[right], d[left], [1], 1)
    cfg = m.request(order=3, two_particle=True, probes=[dict(kind="spin")],
                    momenta=[[.5]], limits=dict(max_states=4096, reuse_response=False),
                    symmetry=dict(enabled=True,action="fixed",require_reduction=True))
    a, b = check(cfg)
    for r in (a,b):
        out = r.pair_bound_series([[.5]], cutoff=9, mesh=32)[0]
        pole, = (p for p in out["shells"][0]["poles"] if p["multiplicity"] == 3)
        assert pole["status"] == "bound"
        close(pole["energy"], [2,-.25,.15625,-.0234375])
        close([4*t[0][0][0] for t in pole["tensor"]], [0,0,.125,.0625,7/1536])


@automatic
@pytest.mark.parametrize("compass", [False, True])
def test_field_selected_square_group(compass):
    cfg = model("heisenberg_compass_square")
    cfg["model"]["field"] = [0, 0, 3]
    if not compass:
        for b in cfg["model"]["bonds"]:
            b["J"] = np.diag([-1., -1., -.8]).tolist()
    cfg["observable"]["direction"] = [0, 0, 1]
    cfg["expansion"] = dict(kind="high_field", order=6, excitations=True,
                            momenta=[[.37, .19]])
    cfg["symmetry"] = dict(enabled=True, action="fixed")
    assert glc.symmetry(cfg)["verified_operations"] == (4 if compass else 8)
    cfg["symmetry"] = signed()
    a, _ = check(cfg, 6)
    assert a["symmetry"]["verified_operations"] == 8


def test_restricted_subspace_and_explicit_controls():
    cfg = rotated_chain()
    cfg["expansion"]["excitation_levels"] = [[1], [1]]
    with pytest.raises(ValueError, match="multiplet|retained"):
        glc.symmetry(cfg)
    cfg = exchange_xy()
    # K alone does not preserve the sign of the directed interaction.
    cfg["symmetry"]["generators"][0].update(rotation=np.eye(3, dtype=int).tolist())
    with pytest.raises(ValueError, match="perturbation"):
        glc.run(cfg)
    m = rung_lattice(d=1)
    cfg = m.request(order=1, symmetry=dict(enabled=True, action="explicit",
                    require_reduction=True, generators=[
                        dict(rotation=np.diag([1,1,-1]))]))
    with pytest.raises(ValueError, match="no nontrivial symmetry"):
        glc.run(cfg)


@pytest.mark.skipif(not glc.has_exact, reason="requires GMP")
def test_exact_driver_keeps_its_own_verifier():
    cfg = glc.load_example("neel_square_sites", arithmetic="rational")
    cfg["symmetry"] = signed()
    with pytest.raises(ValueError, match="unsupported in rational"):
        glc.run(cfg, order=2, threads=1, arithmetic="rational")


@pytest.mark.skipif(glc.has_spglib, reason="tests the no-spglib configuration")
def test_automatic_without_spglib():
    with pytest.raises(RuntimeError, match="spglib"):
        glc.run(model("kitaev_111"), order=2, threads=1)
    check(exchange_xy(), 2)


def test_plaquette_with_off_center_origin():
    square = glc.Block()
    spins = [square.add_spin(.5, p) for p in [(0,0), (.5,0), (.5,.5), (0,.5)]]
    for i in range(4):
        square.add_exchange(spins[i-1], spins[i], 1)
    m = glc.Model(2)
    v = m.add_site(square)
    for a, b, delta in [(1,0,[1,0]), (2,3,[1,0]), (3,0,[0,1]), (2,1,[0,1])]:
        m.add_exchange(v[spins[a]], v[spins[b]], delta, 1)
    rotation = [[0,-1,0], [1,0,0], [0,0,1]]
    cfg = m.request(order=1, probes=[dict(kind="spin")], momenta=[[.2,.31]],
                    limits=dict(max_states=1024),
                    symmetry=dict(enabled=True, action="explicit", require_reduction=True,
                                  generators=[dict(rotation=rotation, translation=[.5,0,0])]))
    info = glc.symmetry(cfg)
    assert info["verified_operations"] == 4
    assert info["operations"][1]["constituent_map"] == [[1,2,3,0]]
    check(cfg, 1)
    cfg["symmetry"]["generators"][0]["constituent_map"] = [[0,1,2,3]]
    with pytest.raises(ValueError, match="block_covering"):
        glc.run(cfg)


def test_glide_triplet_and_pair_splittings():
    path = Path(__file__).resolve().parents[1]/"examples/python/symmetry_ladder.py"
    cfg = runpy.run_path(str(path))["ladder"]()
    info = glc.symmetry(cfg)
    for d in info["operations"][1]["sector"]:
        close(np.asarray(d)[:, :, 0], -np.eye(3))
        close(np.asarray(d)[:, :, 1], 0)
    a, _ = check(cfg, 3)
    values = a.spectrum([[.17, 0, z] for z in [0, .5, 1]], at=.2)
    close([q["degenerate_groups"][0]["summed_tensor"][0][0][0] for q in values], [0,.25,.5])
    # Adjacent triplets have T1.T2 eigenvalues -2, -1, 1 for J=0,1,2.
    pairs = a["two_particle"]
    indices = [i for i, p in enumerate(pairs["pair_types"])
               if p["relative"] == [0, 0, 0] and p["a"] < 3 <= p["b"]]
    assert len(indices) == 9
    matrix = np.zeros((9, 9), dtype=complex)
    for t in pairs["interaction"]:
        i, j = t["row"], t["column"]
        if i in indices and j in indices and t["displacement"] == [0,0,0]:
            matrix[indices.index(i), indices.index(j)] = complex(*t["coefficients"][1])
    close(matrix, matrix.conj().T)
    close(np.linalg.eigvalsh(matrix), [-2]+[-1]*3+[1]*5)


@automatic
def test_sixth_order_thermal_dimers():
    block = glc.Block()
    a, b = [block.add_spin(.5, [0, 0, z]) for z in [-.25, .25]]
    block.add_exchange(a, b, 1)
    m = glc.Model()
    s, t = m.add_site(block), m.add_site(block, [.5])
    for i in (a,b):
        m.add_exchange(s[i], t[i], [0], .2)
    cfg = m.request(order=6, kind="high_temperature", symmetry=True)
    r, _ = check(cfg, 6)
    # Independent four-spin exchange from two-bit permutations.
    h = np.zeros((16, 16))
    for i, j, scale in [(0,1,1), (2,3,1), (0,2,.2), (1,3,.2)]:
        for n in range(16):
            swap = ((n >> i) ^ (n >> j)) & 1
            h[n ^ (swap << i) ^ (swap << j), n] += scale/2
            h[n, n] -= scale/4
    energies = np.linalg.eigvalsh(h)
    z, logz = [1.], [np.log(16.)]
    import math
    for n in range(1, 7):
        z.append(np.mean((-energies)**n)/math.factorial(n))
        logz.append(z[n]-sum(k*logz[k]*z[n-k] for k in range(1,n))/n)
    close(r.series("log_partition_per_cell").coefficients, logz)


# Spin-space inference uses physical moments from the compiled model.
# Reuse the runnable examples so their geometry stays under test.
spin_examples = runpy.run_path(
    str(Path(__file__).resolve().parents[1]/"examples/python/spin_space.py"))
frame = spin_examples["frame"]
rotated_kitaev = spin_examples["rotated_kitaev"]
triangular = spin_examples["triangular"]


def spin_space(anti=True):
    return dict(enabled=True, action="spin_space", antiunitary=anti, probes="covariant")


def integrated_tensor(result):
    t = np.array(result["dynamics"]["momenta"][0]["total_tensor_series"])
    return t[..., 0] + 1j*t[..., 1]


@automatic
def test_spin_space_in_arbitrary_frames():
    rng = np.random.default_rng(80352)
    for make, maps in [(rotated_kitaev, 12), (lambda **kw: triangular(2, **kw), 36)]:
        ref = glc.run(make(orientation=np.eye(3)), symmetry=False, threads=1)
        for _ in range(24):
            r, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(r) < 0:
                r[:, 0] *= -1
            result = glc.run(make(orientation=r), threads=1)
            assert result["symmetry"]["verified_operations"] == maps
            close(result["bands"][0]["energies"], ref["bands"][0]["energies"])
            close(integrated_tensor(result), r @ integrated_tensor(ref) @ r.T)


@automatic
def test_tilted_triangular_spin_space():
    cfg = triangular()
    report = glc.symmetry(cfg)
    assert report["spin_space"]["reference_rank"] == 2
    assert report["spin_space"]["residual_freedom"] == "O(1)"
    assert report["distinct_lattice_maps"] == 36
    axes = np.array(cfg["expansion"]["reference_axes"])
    for op in report["operations"]:
        r = np.array(op["spin"])
        close(axes @ r.T, axes[op["basis_map"]])
        close(np.linalg.det(r), 1.)
    a, _ = check(cfg, 3)
    assert a["symmetry"]["clusters_reused"] > 0
    # The tilted plane has no accidental signed-axis rotations.
    assert glc.symmetry(dict(cfg, symmetry=signed()))["distinct_lattice_maps"] == 6
    cfg["dynamics"]["probes"] = cfg["dynamics"]["probes"][:1]
    single, _ = check(cfg, 2)
    assert single["symmetry"]["verified_operations"] == 36
    assert single["symmetry"]["added_probe_components"] == 6
    cfg["symmetry"]["probes"] = "invariant"
    assert glc.symmetry(cfg)["distinct_lattice_maps"] == 6


@automatic
@pytest.mark.parametrize("as_local", [False, True])
def test_rotated_kitaev_spin_space(as_local):
    cfg = rotated_kitaev()
    if as_local:
        cfg = local(cfg)
    report = glc.symmetry(cfg)
    assert report["spin_space"]["reference_rank"] == 1
    assert report["spin_space"]["vector_rank"] == 3
    assert report["distinct_lattice_maps"] == 12
    assert glc.symmetry(dict(cfg, symmetry=spin_space(False)))["distinct_lattice_maps"] == 6
    assert glc.symmetry(dict(cfg, symmetry=signed()))["distinct_lattice_maps"] == 2
    for op in report["operations"]:
        close(np.linalg.det(op["spin"]), -1. if op["antiunitary"] else 1.)
    # Each inferred lift can be replayed by the explicit interface.
    keys = ("rotation", "translation", "spin", "antiunitary")
    replay = dict(enabled=True, action="explicit", antiunitary=True, probes="covariant",
                  generators=[{k: op[k] for k in keys} for op in report["operations"]])
    assert glc.symmetry(dict(cfg, symmetry=replay))["distinct_lattice_maps"] == 12
    a, _ = check(cfg, 4)
    # Rotate a tensor from the original [111] input as an independent
    # check on the active spin convention and the order of the two probes.
    ref = model("kitaev_111_dynamics")
    ref["expansion"]["momenta"] = cfg["expansion"]["momenta"]
    b = glc.run(ref, order=4, symmetry=False, threads=1)
    close(integrated_tensor(a), frame() @ integrated_tensor(b) @ frame().T)
    cfg["expansion"]["two_particle"] = True
    cfg["static_structure"] = dict(probes=cfg["dynamics"]["probes"], momenta=[[.17,.13]])
    pair, _ = check(cfg, 3)
    for name in ["local" if as_local else "pair", "static"]:
        group = pair["symmetry"]["passes"][name]
        assert group["verified_operations"] == 12 and group["clusters_reused"] > 0
    cfg["model"]["bonds"][0]["J"][0][0] += .0001
    assert glc.symmetry(cfg)["distinct_lattice_maps"] == 2


@automatic
def test_non_coplanar_spin_space():
    # A four-cycle of the tetrahedron is improper. Its square is proper.
    m = glc.Model()
    spins = [m.add_spin(.5, position=[i/4], field=(frame() @ d).tolist())
             for i, d in enumerate([[1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]])]
    for i in range(4):
        m.add_exchange(spins[i], spins[(i+1) % 4], [int(i == 3)], 1)
    cfg = m.request(order=3, excitations=True, momenta=[[.123]], symmetry=spin_space())
    report = glc.symmetry(cfg)
    assert report["spin_space"]["reference_rank"] == 3
    assert report["distinct_lattice_maps"] == 8
    assert glc.symmetry(dict(cfg, symmetry=spin_space(False)))["distinct_lattice_maps"] == 4
    check(cfg, 3)


@automatic
def test_transverse_axes_and_free_complement():
    cfg = model("heisenberg_compass_square")
    cfg.pop("observable")
    r = frame()
    cfg["model"]["field"] = (r @ [0,0,3]).tolist()
    for b in cfg["model"]["bonds"]:
        b["J"] = (r @ b["J"] @ r.T).tolist()
    cfg["expansion"] = dict(kind="high_field", excitations=True, order=3)
    cfg["symmetry"] = spin_space()
    report = glc.symmetry(cfg)
    assert report["spin_space"]["vector_rank"] == 1
    assert report["spin_space"]["residual_freedom"] == "discrete"
    assert report["spin_space"]["fixed_circles"] > 0
    assert report["distinct_lattice_maps"] == 8
    check(cfg, 3)
    # Directed XY exchange has degenerate symmetric transverse eigenvalues.
    # Complex conjugation is essential to exchange x and y axes.
    cfg = exchange_xy(1)
    cfg["symmetry"] = spin_space()
    report = glc.symmetry(cfg)
    assert report["spin_space"]["residual_freedom"] == "O(2)"
    assert report["distinct_lattice_maps"] == 4
    assert glc.symmetry(dict(cfg, symmetry=spin_space(False)))["distinct_lattice_maps"] == 2
    cfg["expansion"]["two_particle"] = True
    check(ordinary(cfg), 2)


@automatic
def test_spin_space_unpolarized_and_restricted_cases():
    dimer = rung_lattice().request(order=2, excitations=True, symmetry=spin_space())
    for cfg in (dimer, model("heisenberg_square"), model("pyrochlore_anisotropic")):
        cfg["symmetry"] = spin_space()
        report = glc.symmetry(cfg)
        assert report["spin_space"]["reference_rank"] == 0
        check(cfg, 2)
    cfg = model("heisenberg_compass_square_spin_one")
    cfg.pop("observable", None)
    cfg["model"]["sites"][0]["spin"] = 4
    cfg["limits"].update(site_level_bound=True, require_site_certificate=True)
    cfg["symmetry"] = spin_space()
    check(cfg, 3)
    with pytest.raises(ValueError, match="physical spins"):
        glc.symmetry(dict(rotated_chain(), symmetry=spin_space()))
    cfg = model("spin_one_multilevel")
    cfg["symmetry"] = dict(spin_space(), require_reduction=True)
    with pytest.raises(ValueError, match="no nontrivial symmetry"):
        glc.run(cfg, order=2, threads=1)


@pytest.mark.skipif(glc.has_spglib, reason="requires a build without spglib")
def test_spin_space_requires_spglib():
    with pytest.raises(RuntimeError, match="spglib"):
        glc.symmetry(triangular(2))
    glc.run(triangular(2), symmetry=False)


square_exchange = spin_examples["square_exchange"]


@automatic
@pytest.mark.parametrize("angle", [.371, .823, 1.39, 2.51])
def test_oblique_compass_circle(angle):
    cfg = square_exchange(angle=angle)
    info = glc.symmetry(cfg)
    fit = info["spin_space"]
    assert fit["reference_rank"] == fit["vector_rank"] == 1
    assert fit["residual_freedom"] == "discrete"
    assert fit["fixed_circles"] and not fit["free_circles"]
    assert info["verified_operations"] == 8
    assert info["added_probe_components"] == 2
    # Interchanging the two oblique axes is a transverse reflection.
    # It preserves the field. Either common sign is allowed on the two axes.
    for op in info["operations"]:
        r = frame().T @ op["spin"] @ frame()
        close(r[:, 2], [0, 0, 1])
        if op["rotation"][0][1]:
            assert op["antiunitary"]
            v = np.array([np.cos(angle), np.sin(angle), 0])
            close(np.outer(r[:, 0], r[:, 0]), np.outer(v, v))
    a, _ = check(cfg, 3)
    assert len(a["dynamics"]["probes"]) == 1
    cfg["symmetry"]["antiunitary"] = False
    assert glc.symmetry(cfg)["verified_operations"] == 4


@automatic
@pytest.mark.parametrize("dm", [True, False])
def test_rank_zero_exchange_anchor(dm):
    cfg = square_exchange(field=0, dm=dm)
    g = glc.symmetry(cfg)
    assert g["spin_space"]["reference_rank"] == g["spin_space"]["vector_rank"] == 0
    assert g["spin_space"]["additional_axes"] == 1
    assert g["spin_space"]["residual_freedom"] == "discrete"
    assert g["verified_operations"] == 8
    bonds = cfg["model"]["bonds"]
    for op in g["operations"]:
        for i, b in enumerate(bonds):
            d = np.array(op["rotation"])[:, i]
            target = np.array(bonds[np.argmax(abs(d))]["J"])
            r = np.array(op["spin"])
            close(r @ b["J"] @ r.T, target if d.sum() > 0 else target.T)
    check(cfg, 4)
    bonds[1]["J"][0][0] += .0001
    assert glc.symmetry(cfg)["verified_operations"] < 8
    check(cfg, 3, reuse=False)


@automatic
def test_continuous_exchange_freedom():
    for field in (0., 3.):
        cfg = square_exchange(field=field, angle=None)
        g = glc.symmetry(cfg)
        assert g["spin_space"]["residual_freedom"] == "O(2)"
        assert g["spin_space"]["free_circles"] and not g["spin_space"]["fixed_circles"]
        check(cfg, 3)
    cfg = square_exchange(field=0)
    for bond in cfg["model"]["bonds"]:
        bond["J"] = np.eye(3).tolist()
    assert glc.symmetry(cfg)["spin_space"]["residual_freedom"] == "O(3)"
    check(cfg, 4)


@automatic
@pytest.mark.parametrize("as_local", [False, True])
@pytest.mark.parametrize("pair", [False, True])
def test_single_channel_completion(as_local, pair):
    cfg = rotated_kitaev()
    if as_local:
        cfg = local(cfg)
    cfg["expansion"]["two_particle"] = pair
    cfg["limits"]["max_states"] = 4096
    cfg["dynamics"]["probes"] = cfg["dynamics"]["probes"][:1]
    cfg["static_structure"] = dict(probes=cfg["dynamics"]["probes"], momenta=[[.17, .13]])
    a, b = check(cfg, 3)
    for key in ["static", "local" if as_local else ("pair" if pair else "ground")]:
        report = a["symmetry"]["passes"][key]
        assert report["verified_operations"] == 12
        assert report["added_probe_components"] == 4
        assert report["clusters_reused"]
    assert len(a["dynamics"]["probes"]) == 1
    assert a["static_structure"]["components"] == b["static_structure"]["components"]
    if pair:
        assert len(a["two_particle"]["probes"]) == 1
        close(*[r.pair_weight_series([[.17, .13]])[0]["total_tensor_series"] for r in (a, b)])
    cfg["symmetry"]["probes"] = "invariant"
    assert glc.symmetry(cfg)["verified_operations"] == 2


@automatic
@pytest.mark.parametrize("share", [False, True])
def test_missing_bond_roots(share):
    cfg = model("kitaev_111_bond_dynamics")
    cfg["symmetry"] = dict(enabled=True, action="spin_space", antiunitary=True)
    cfg["limits"].update(max_states=4096, reuse_response=share)
    cfg["expansion"].update(two_particle=True, momenta=[[.13, .21]])
    cfg["dynamics"]["probes"] = cfg["dynamics"]["probes"][-1:]
    a, b = check(cfg, 3)
    assert len(a["two_particle"]["probes"]) == 1
    assert a["symmetry"]["added_probe_components"] == 2
    assert a["symmetry"]["verified_operations"] == 12
    close(*[r.pair_weight_series([[.13, .21]])[0]["total_tensor_series"] for r in (a, b)])


@automatic
def test_hidden_block_roots_and_pair_anchors():
    parts = [dict(a=0, b=0, delta=[1, 0], left="S0.x", right="S0.z")]
    cfg = rung_lattice().request(order=2, excitations=True, two_particle=True,
        probes=[dict(kind="components", components=parts)], momenta=[[.13, .17]],
        symmetry=dict(enabled=True, action="axial"), limits=dict(max_states=8192))
    a, b = [glc.run(cfg, symmetry=s, threads=1) for s in (True, False)]
    assert a["symmetry"]["added_probe_components"] > 0
    assert a["symmetry"]["clusters_reused"] > 0
    close(*[r.pair_weight_series([[.13, .17]])[0]["total_tensor_series"] for r in (a, b)])
    compare(a, b)


def raw_channel_problem(anti):
    # A genuine three-level system, with no constituent spins. The two sites
    # measure different transitions, so a half-cell shift needs both partners.
    cfg = rotated_chain()
    src = cfg["dynamics"]["probes"]
    probe = copy.deepcopy(src[0])
    probe["matrices"][1] = src[1]["matrices"][1]
    probe["matrices"][0][0][1] = [1., .3]
    probe["matrices"][0][1][0] = [1., -.3]
    cfg["dynamics"]["probes"] = [probe]
    cfg["static_structure"]["probes"] = [probe]
    if anti:
        sym = cfg["symmetry"]
        g = sym["generators"][0]
        sym["antiunitary"] = g["antiunitary"] = True
        # The return map of U K is U^T K.
        g["local"][1]["U"] = np.transpose(g["local"][0]["U"], (1, 0, 2)).tolist()
    return cfg


@pytest.mark.parametrize("anti", [False, True])
@pytest.mark.parametrize("arithmetic", ["floating", "quad"] if glc.has_quad else ["floating"])
def test_general_local_channel_completion(anti, arithmetic):
    cfg = raw_channel_problem(anti)
    cfg["expansion"]["arithmetic"] = arithmetic
    a, b = check(cfg, 3)
    assert len(a["dynamics"]["probes"]) == len(a["two_particle"]["probes"]) == 1
    for name in ("local", "static"):
        p = a["symmetry"]["passes"][name]
        assert p["verified_operations"] == 2 and p["added_probe_components"] == 2
        assert p["clusters_reused"]
    close(*[r.pair_weight_series([[.213]])[0]["total_tensor_series"] for r in (a, b)])
    cfg["symmetry"]["probes"] = "invariant"
    with pytest.raises(ValueError, match="no nontrivial symmetry"):
        glc.symmetry(cfg)


@automatic
@pytest.mark.parametrize("thermal", [True, False])
def test_local_exchange_inference(thermal):
    cfg = square_exchange(field=0 if thermal else 3, dm=thermal)
    cfg = local(cfg)
    a, _ = check(cfg, 3)
    info = a["symmetry"]
    assert info["spin_space"]["reference_rank"] == int(not thermal)
    assert info["spin_space"]["residual_freedom"] == "discrete"
    assert info["verified_operations"] == 8


@automatic
def test_singlet_block_oblique_exchange():
    # The singlet gives no reference axis. Two constituent spins per
    # block share the same action, with a possible layer exchange.
    dimer = glc.Block()
    a = dimer.add_spin(.5, [0, 0, -.25])
    b = dimer.add_spin(.5, [0, 0, .25])
    dimer.add_exchange(a, b, 1.)
    m = glc.Model(2)
    v = m.add_site(dimer)
    for bond in square_exchange(field=0)["model"]["bonds"]:
        for i in (a, b):
            m.add_exchange(v[i], v[i], bond["delta"][:2], .2*np.array(bond["J"]))
    probes = [dict(kind="spin", direction=[1, 0, 0])]
    cfg = m.request(order=2, excitations=True, probes=probes, momenta=[[.17, .23, 1]],
                    static_structure=dict(probes=probes, momenta=[[.17, .23, 1]]),
                    symmetry=dict(enabled=True, action="spin_space", antiunitary=True),
                    limits=dict(max_states=4096))
    g = glc.symmetry(cfg)
    assert g["spin_space"]["reference_rank"] == 0
    assert g["spin_space"]["residual_freedom"] == "discrete"
    assert g["distinct_lattice_maps"] == 8
    assert g["added_probe_components"] > 0
    a, _ = check(cfg, 2)
    assert a["symmetry"]["passes"]["static"]["clusters_reused"]

staggered_onsite = runpy.run_path(
    str(Path(__file__).resolve().parents[1]/"examples/python/onsite_symmetry.py"))["staggered"]


def generators(t):
    sz = np.diag(t/2 - np.arange(t+1))
    i = np.arange(1, t+1)
    sp = np.diag(np.sqrt(i*(t+1-i)), 1)
    return np.array([(sp+sp.T)/2, (sp-sp.T)/(2j), sz])


@pytest.mark.parametrize("t", [1,2,3,4,7,12])
def test_irreducible_tensors(t):
    sx, sy, sz = generators(t)
    sm = sx-1j*sy
    rng = np.random.default_rng(127)
    h = rng.normal(size=sz.shape)+1j*rng.normal(size=sz.shape)
    rows = glc.spin_multipoles(h)
    assert list(map(len,rows)) == list(range(1, 2*t+2, 2))
    reconstructed = np.zeros_like(h)
    for k,row in enumerate(rows):
        for q,b in enumerate(row,-k):
            v = np.array(glc.spin_tensor(spin=Fraction(t, 2), rank=k, q=q))
            close(np.vdot(v,v), 1)
            close(np.vdot(v,h), b)
            close(sz@v-v@sz, q*v)
            if q > -k:
                close(sm@v-v@sm, np.sqrt((k+q)*(k-q+1))*np.array(glc.spin_tensor(spin=Fraction(t, 2), rank=k, q=q-1)))
            reconstructed += b*v
    close(reconstructed,h)


def test_invalid_spin_tensors():
    for t,k,q in [(0,0,0),(2,3,0),(2,1,-2)]:
        with pytest.raises(ValueError):
            glc.spin_tensor(spin=Fraction(t, 2), rank=k, q=q)
    for h in ([[1]], [[1,2],[1]], [[np.nan,1],[1,2]]):
        with pytest.raises(ValueError):
            glc.spin_multipoles(h)


@automatic
@pytest.mark.parametrize("block", [False,True])
@pytest.mark.parametrize("q", [2,3,4])
def test_onsite_harmonic(q,block):
    cfg = staggered_onsite(q, 2, block)
    g = glc.symmetry(cfg)
    assert g["distinct_lattice_maps"] == 4
    assert g["spin_space"]["onsite_circles"] > 0
    for op in g["operations"]:
        if op["basis_map"] == [1,0]:
            z = complex(op["spin"][0][0],op["spin"][1][0])
            close(z**q,-1)
    check(cfg,2)
    cfg["model"]["sites"][1]["onsite"][0][-1][0] *= .9
    cfg["model"]["sites"][1]["onsite"][-1][0][0] *= .9
    assert glc.symmetry(cfg)["distinct_lattice_maps"] == 2


@automatic
@pytest.mark.parametrize("block", [False,True])
def test_antiunitary_onsite_harmonic(block):
    cfg = staggered_onsite(3, 2, block, phase=.737)
    assert glc.symmetry(cfg)["distinct_lattice_maps"] == 2
    cfg["symmetry"]["antiunitary"] = True
    g = glc.symmetry(cfg)
    assert g["distinct_lattice_maps"] == 4
    assert all(op["antiunitary"] for op in g["operations"] if op["basis_map"] == [1,0])
    check(cfg,2)


@automatic
@pytest.mark.parametrize("block", [False,True])
@pytest.mark.parametrize("thermal", [False,True])
def test_tilted_onsite_quadrupole(block,thermal):
    cfg = staggered_onsite(2, 2, block, thermal)
    # Change the quantization frame independently of the lattice axes.
    n = np.array([2.,-3.,5.])/np.sqrt(38)
    angle = .845
    w,v = np.linalg.eigh(np.einsum("i,ijk->jk", n, generators(2)))
    u = (v*np.exp(-1j*angle*w))@v.T.conj()
    if not thermal:
        z = np.array([0.,0.,1.])
        cfg["model"]["field"] = list(2*(z*np.cos(angle)+np.cross(n,z)*np.sin(angle)
                                      + n*n[2]*(1-np.cos(angle))))
    for site in cfg["model"]["sites"]:
        a = np.asarray(site["onsite"])
        h = u @ (a[:,:,0]+1j*a[:,:,1]) @ u.T.conj()
        site["onsite"] = np.stack((h.real,h.imag),axis=-1).tolist()
    g = glc.symmetry(cfg)
    assert g["distinct_lattice_maps"] == 4
    assert g["spin_space"]["onsite_axis"] == thermal
    check(cfg,2)


@automatic
@pytest.mark.parametrize("q", [3,4])
@pytest.mark.parametrize("block", [False,True])
def test_pure_multipole_zero_field(q,block):
    cfg = staggered_onsite(q, 2, block, thermal=True)
    g = glc.symmetry(cfg)
    assert g["distinct_lattice_maps"] == 4
    assert g["spin_space"]["vector_rank"] == 0
    assert g["spin_space"]["onsite_axis"]
    assert g["spin_space"]["onsite_circles"] > 0
    check(cfg,2)


@automatic
@pytest.mark.parametrize("index", [0,1])
def test_onsite_constituent_trace(index):
    a = np.array(glc.spin_tensor(spin=1, rank=2, q=2))
    m = glc.Model(1, field=[0,0,2], lattice=np.diag([1,2,3]))
    ends = []
    for i in (0,1):
        block = glc.Block()
        h = .17*(-1)**i*(a+a.T.conj())
        spins = [block.add_spin(1, [0,0,j*.1], onsite=h) if j==index else
                 block.add_spin(.5, [0,0,j*.1]) for j in range(2)]
        block.add_exchange(*spins, .13)
        ends.append(m.add_site(block, [i/2])[spins[index]])
    for dx in (-1,0):
        m.add_exchange(*ends, [dx], .23)
    cfg = m.request(order=2, symmetry=dict(enabled=True,action="spin_space"),
                    limits=dict(max_states=4096))
    g = glc.symmetry(cfg)
    assert g["distinct_lattice_maps"] == 4
    assert g["spin_space"]["onsite_circles"] > 0
    check(cfg,2)


@automatic
def test_cubic_onsite_has_no_preferred_line():
    # Cubic symmetry makes both the rank-two projection and the traceless
    # angular Gram tensor vanish. Leave the extra direction unspecified.
    cfg = staggered_onsite(4, 2, thermal=True)
    h = sum(np.linalg.matrix_power(a,4) for a in generators(4))
    for site in cfg["model"]["sites"]:
        site["onsite"] = np.stack((h.real,h.imag),axis=-1).tolist()
    g = glc.symmetry(cfg)
    assert not g["spin_space"]["onsite_axis"]
    assert g["spin_space"]["vector_rank"] == 0
    check(cfg,2)


def test_rotated_cubic_frame_with_supplied_generator():
    # The rank-four anisotropy fixes a triad, but its second moments are scalar.
    cfg = staggered_onsite(4, 2, thermal=True)
    s = generators(4)
    h = .017*sum(np.linalg.matrix_power(a,4) for a in s)
    n = np.array([1.,2.,3.])/np.sqrt(14)
    r = 2*np.outer(n,n)-np.eye(3)
    w, v = np.linalg.eigh(np.einsum("i,ijk->jk",n,s))
    u = (v*np.exp(-1j*np.pi*w))@v.T.conj()
    for site, a in zip(cfg["model"]["sites"], (h,u@h@u.T.conj()),strict=True):
        site["onsite"] = np.stack((a.real,a.imag),axis=-1).tolist()
    if glc.has_spglib:
        implicit = glc.symmetry(cfg)
        assert not implicit["spin_space"]["onsite_axis"]
        assert all(op["basis_map"] == [0,1] for op in implicit["operations"])
    cfg["symmetry"] = dict(enabled=True,action="explicit",require_reduction=True,
                           generators=[dict(rotation=np.eye(3,dtype=int).tolist(),
                                            translation=[.5,0,0],spin=r.tolist())])
    assert any(op["basis_map"] == [1,0] for op in glc.symmetry(cfg)["operations"])
    check(cfg,2)


def test_bond_orbits_half_cell_and_counterterm():
    # Translation by half a cell moves only one basis site across the boundary.
    # The nonsymmetric tensor also distinguishes the two orientations.
    m = glc.model(glc.unit_cell([1]), field=[.1, 0, 2.5])
    a, b = m.add_spin(.5, position=[0]), m.add_spin(.5, position=[.5])
    j = [[.22,.13,0],[-.13,.18,.06],[0,.06,.1]]
    m.add_exchange(a, b, [0], j)
    m.add_exchange(b, a, [1], j)
    g = dict(rotation=np.eye(3, dtype=int), translation=[.5,0,0])
    sym = dict(enabled=True, action="explicit", generators=[g], require_reduction=True)
    c = glc.high_field(m, reference_fields=[[0,0,3]]*2, symmetry=sym, order=4)
    c.add_excitations(momenta=[[.137],[-.281]], evaluate_at=.2)
    c.add_dynamical_structure_factor(glc.cartesian_spins())
    cfg = c.request()
    cfg.setdefault("limits", {})["selection_rules"] = False
    reduced, _ = check_high_field_orbits(cfg, 4)
    assert reduced["cluster_orbits"] * 2 == reduced["cluster_count"]


@automatic
@pytest.mark.parametrize("dim,ops", [(2,8), (3,48)])
def test_bond_orbits_stabilizers_and_limits(dim,ops):
    cfg = glc.load_example("tfim_chain_dynamics")
    cfg["model"]["dimension"] = dim
    bond = cfg["model"]["bonds"][0]
    cfg["model"]["bonds"] = [dict(bond, delta=v) for v in np.eye(3, dtype=int).tolist()[:dim]]
    cfg["symmetry"] = dict(enabled=True)
    cfg["expansion"]["momenta"] = [[.123,-.271,.213][:dim]]
    r, _ = check_high_field_orbits(cfg, 4)
    assert r["symmetry"]["verified_operations"] == ops
    assert r["cluster_orbits"] < r["cluster_count"] < ops * r["cluster_orbits"]
    # A single undirected bond has many operations fixing it.
    first = glc.run(cfg, order=1)
    assert first["cluster_count"] == dim and first["cluster_orbits"] == 1
    cfg["limits"]["max_clusters"] = r["cluster_orbits"]
    events = []
    limited = glc.run(cfg, order=4, progress=lambda n,k: events.append((n,k)))
    assert sum(k for n,k in events) == r["cluster_orbits"]
    compare(limited, r)
    with pytest.raises(RuntimeError, match="max_clusters"):
        glc.run(cfg, order=4, symmetry=False)
    cfg["limits"]["max_clusters"] -= 1
    with pytest.raises(RuntimeError, match="max_clusters"):
        glc.run(cfg, order=4)
    cfg["limits"].update(max_clusters=100000, max_states=2)
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(cfg, order=4)


@automatic
def test_high_field_bond_observable_connects_separate_components():
    cfg = glc.load_example("tfim_chain_dynamics")
    cfg["model"]["dimension"] = 2
    cfg["model"]["bonds"].append(dict(cfg["model"]["bonds"][0], delta=[0,1,0]))
    cfg["model"]["field"] = [2, 0, .25]
    cfg["symmetry"] = dict(enabled=True)
    cfg["observable"] = dict(kind="bond", bond_indices=[0,1],
                             tensor=np.diag([0,0,1]).tolist())
    cfg.pop("dynamics")
    cfg["expansion"] = dict(kind="high_field", excitations=False, order=3)
    cfg["limits"].update(selection_rules=False)
    check_high_field_orbits(cfg, 3)


@automatic
def test_high_field_reduced_symmetry_and_asymmetric_control():
    cfg = glc.load_example("tfim_chain_dynamics")
    cfg["model"]["dimension"] = 2
    cfg["model"]["bonds"].append(dict(cfg["model"]["bonds"][0], delta=[0,1,0],
                                      J=np.diag([0,0,-2]).tolist()))
    cfg["symmetry"] = dict(enabled=True)
    cfg["expansion"]["momenta"] = [[.137,-.193]]
    reduced, _ = check_high_field_orbits(cfg, 4)
    assert reduced["symmetry"]["verified_operations"] == 4
    # Two inequivalent, directional exchanges remove both reflections.
    for i,bond in enumerate(cfg["model"]["bonds"]):
        bond["J"][1][2] = .125*(i+1)
    plain, _ = check(cfg, 3, reuse=False)
    assert plain["symmetry"]["verified_operations"] == 1
    assert plain["cluster_orbits"] == 0 and plain["cluster_limit_counts"] == "translation classes"


@automatic
def test_high_field_chain_stabilizer_and_no_symmetry():
    # Reflection stabilizes every nearest-neighbour interval. The three probe
    # channels still have to be counted exactly once at each displacement.
    cfg = glc.load_example("tfim_chain_dynamics")
    cfg["symmetry"] = dict(enabled=True)
    cfg["expansion"].update(order=7, momenta=[[.173], [-.311]])
    reduced, _ = check_high_field_orbits(cfg, 7, reuse=False)
    assert reduced["cluster_count"] == reduced["cluster_orbits"] == 7
    assert reduced["symmetry"]["clusters_reused"] == 0
    cfg["symmetry"]["enabled"] = False
    a = glc.run(cfg, threads=1)
    cfg["limits"]["high_field_orbits"] = False
    b = glc.run(cfg, threads=1)
    for key in ("series", "hopping", "dynamics", "bands", "cluster_orbits", "cluster_count"):
        assert a[key] == b[key]
