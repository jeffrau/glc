"""Ordered inventories, thermodynamic sources and zero-temperature observables."""
from copy import deepcopy
from threading import get_ident

import glc
import pytest


def paired(cfg, expected_defer, *, parallel=False):
    """Force every combination with the same finite-kernel settings."""
    cfg = deepcopy(cfg)
    limits = cfg.setdefault("limits", {})
    limits["threads"] = 4 if glc.has_openmp else 1
    caller = get_ident()
    controls = []
    for workers in [False, True]:
        for defer in [False, True]:
            events = []
            def record(n, count):
                assert get_ident() == caller
                events.append((n, count))
            limits.update(thermal_defer_sources=defer, parallel_enumeration=workers)
            r = glc.run(cfg, progress=record)
            stats = r["enumeration"]
            assert stats["deferred_onsite_sources"] == (defer and expected_defer)
            if not workers or not glc.has_openmp:
                assert stats["worker_threads"] == 1
            elif parallel:
                assert stats["worker_threads"] > 1
            if controls:
                ref, prior = controls[0]
                assert events == prior
                for key in ("series", "cluster_count", "cluster_orbits", "hopping", "bands",
                            "weight_storage", "clusters_pruned", "kernel_batching", "static_structure"):
                    assert r.get(key) == ref.get(key), key
            controls.append((r, events))
    for idx in (0, 1):
        serial, threaded = (controls[i][0]["enumeration"] for i in (idx, idx+2))
        for k in ("candidate_extensions", "accepted_extensions"):
            assert serial[k] == threaded[k]
    return controls[0][0], controls[-1][0]


def test_full_thermal_response():
    cfg = glc.load_example("heisenberg_square")
    cfg.pop("observable", None)
    cfg["symmetry"] = dict(enabled=glc.has_spglib)
    cfg["expansion"]["order"] = 8
    cfg["observables"] = glc.magnetic_moments()
    base, fast = paired(cfg, True, parallel=True)
    assert fast["enumeration"]["candidate_extensions"] < base["enumeration"]["candidate_extensions"]


def test_source_only_bond_and_one_site_with_field():
    # Single onsite markers can be deferred. A bond marker links pieces
    # of the graph, and a physical onsite field is part of H.
    j = [[.5,.1,.2],[-.3,.7,0],[.2,-.1,.5]]
    h = [[.2,.1],[.1,-.2]]
    cfg = dict(model=dict(sites=[dict(onsite=h), dict(position=[.5])],
                          bonds=[dict(a=0,b=1,delta=[0],J=j), dict(a=1,b=0,delta=[1],J=[[0]*3]*3)]),
               expansion=dict(kind="high_temperature",order=5),
               observables=glc.magnetic_moments() + [
                   dict(name="B",kind="bond",bond_indices=[1],tensor=j),
                   dict(name="offset",kind="onsite",matrices=[h,[[2,0],[0,2]]])])
    paired(cfg, True)
    cfg["model"]["field"] = [.1,-.07,.3]
    paired(cfg, False)
    cfg["model"].pop("field")
    cfg["limits"] = dict(selection_rules=False)
    paired(cfg, False)


def test_composite_thermal_markers():
    block = glc.Block()
    a = block.add_spin(.5)
    b = block.add_spin(.5, position=[0,.25])
    model = glc.Model()
    rung = model.add_site(block)
    model.add_exchange(rung[a], rung[b], shift=[1], J=.5)
    paired(model.request(kind="high_temperature", order=4, observables=glc.magnetic_moments(),
                         limits=dict(max_states=1024)), True)


@pytest.mark.skipif(not glc.has_exact, reason="requires exact arithmetic")
def test_exact_source_flags():
    cfg = glc.load_example("heisenberg_square")
    cfg["symmetry"] = dict(enabled=False)
    cfg["expansion"].update(order=6, arithmetic="rational")
    # Rational coordinates and integer inputs, with exact symbolic thermal metadata.
    cfg["observable"] = dict(kind="spin", direction=[0,0,1])
    paired(cfg, True, parallel=True)


@pytest.mark.parametrize("name,order", [("neel_square_sites", 8), ("neel_square", 4)])
def test_ising_inventories(name,order):
    cfg = glc.load_example(name)
    cfg["expansion"]["algorithm"] = "clusters" if name == "neel_square" else "sites"
    cfg["expansion"]["order"] = order
    cfg["symmetry"] = dict(enabled=False)
    cfg.setdefault("limits", {}).update(max_clusters=150000, max_states=1024)
    paired(cfg, False, parallel=True)


def test_separate_equal_time_enumeration():
    cfg = glc.load_example("neel_square_sites")
    cfg["symmetry"] = dict(enabled=False)
    cfg["expansion"].update(order=8, excitations=False)
    cfg["limits"].update(max_clusters=150000, max_states=1024)
    staggered = dict(kind="spin", direction=[0, 0, 1], weights=[1, -1])
    cfg["static_structure"] = dict(probes=[staggered], momenta=[[.2, .4]])
    base, fast = paired(cfg, False, parallel=True)
    before = base["static_calculation"]["enumeration"]
    after = fast["static_calculation"]["enumeration"]
    assert before["worker_threads"] == 1
    assert (after["worker_threads"] > 1) == glc.has_openmp
    assert before["candidate_extensions"] == after["candidate_extensions"]
    assert before["accepted_extensions"] == after["accepted_extensions"]
