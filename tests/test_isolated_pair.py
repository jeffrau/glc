"""Direct pair poles selected by bare energy, across spin-product references."""
import copy
import math
import random
from pathlib import Path
import runpy

import pytest
import glc

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/python"
neel = runpy.run_path(str(EXAMPLES / "isolated_neel.py"))["configuration"]
chain = runpy.run_path(str(EXAMPLES / "ising_pairs.py"))["configuration"]
graded = runpy.run_path(str(EXAMPLES / "particle_grading.py"))


def direct(c, energy):
    c = copy.deepcopy(c)
    c["expansion"].pop("two_particle", None)
    c["expansion"]["isolated_pair"] = dict(bare_energy=energy)
    return c


def close(a, b):
    if isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            close(x, y)
    else:
        assert a == pytest.approx(b, abs=2e-12, rel=2e-12)


def test_neel_dispersion_and_longitudinal_weight(tmp_path):
    c = neel(2)
    result = glc.run(c, threads=2 if glc.has_openmp else 1)
    result.save(tmp_path / "neel.json")
    r = glc.Result.load(tmp_path / "neel.json")
    assert r.two_particle is None and "bands" not in r and "dynamics" not in r
    block = r["isolated_pair"]
    assert block["free_pair_separation"] == 1 and block["bare_status"] == "bound"
    family = r.isolated_pair_series()
    assert family == block["momenta"]
    assert family[0].probes == ("Sz",)
    assert "isolated_pair_series" in r.describe()
    assert [p.multiplicity for p in family[0].bound_states] == [1, 2, 1]
    assert family[0].poles[0].weight("Sz").order == 5
    for i, point in enumerate(family):
        total = point.total_weight("Sz")
        assert total.name == f"isolated_pair_weight_q{i}_probe0"
        assert total.order == 2
        assert sum(p.weight("Sz") for p in point.poles).truncate(2).coefficients == pytest.approx(
            total.coefficients)
        for state, raw in zip(point.poles, point["poles"], strict=True):
            assert state.energy.name == raw["series_key"]
            assert state.energy.coefficients == pytest.approx(raw["energy"])
            assert state.weight("Sz").order == raw["tensor_order"]
    assert len(block["pair_types"]) == 4
    assert block["one_frozen_solves"] and block["two_frozen_solves"]
    assert block["forbidden_weight_residual"] < 1e-13
    assert "interaction" not in block and block["hamiltonian"]
    assert r.series("energy_per_site").coefficients == pytest.approx([-.5, 0, -1/6])
    assert r.series("observable_per_site").coefficients == pytest.approx([.5, 0, -1/9])
    gamma = [-5/3, -1/3, -1/3, 1/3]
    x, d = [-2/3]*2 + [1/3]*2, [-1/3]*2 + [0]*2
    c["symmetry"] = dict(enabled=False)
    c["limits"].update(reuse_response=False, ising_boundary_reuse=False, excitation_graphs=False,
                       compact_states=False)
    control = glc.run(c)["isolated_pair"]
    for i, (p, other, expected, w) in enumerate(zip(
            block["momenta"], control["momenta"], [gamma, x, d, gamma], [0, 1/9, 1/9, 2/9],
            strict=True)):
        close(p["total_tensor_series"], other["total_tensor_series"])
        assert [b["energy"][2] for b in p["poles"]
                for _ in range(b["multiplicity"])] == pytest.approx(expected)
        for b, ref in zip(p["poles"], other["poles"], strict=True):
            close(b["energy"], ref["energy"])
            close(b["tensor"], ref["tensor"])
            assert r.series(b["series_key"]).coefficients == pytest.approx(b["energy"])
        assert sum(b["tensor"][2][0][0][0] for b in p["poles"]) == pytest.approx(w)
        assert r.series(f"isolated_pair_weight_q{i}_probe0").coefficients == pytest.approx([0, 0, w])


def test_onsite_double_and_grading():
    block = glc.run(direct(graded["axial"](4), 8))["isolated_pair"]
    assert block["pair_types"] == [dict(a=0, b=0, relative=[0]*3)]
    for p in block["momenta"]:
        z = math.cos(math.pi*p["q"][0])**2
        pole, = p["poles"]
        close(pole["energy"], [8, 0, -2*z, 0, 0])
        close([a[0][0][0] for a in pole["tensor"]], [1, 0, -z, 0, 0])
    c = graded["rhombic"](4)
    with pytest.warns(UserWarning, match="Explicit particle grading"):
        full = glc.run(c).pair_bound_series([[0]], cutoff=12)[0]
    with pytest.warns(UserWarning, match="Explicit particle grading"):
        block = glc.run(direct(c, 6.1))["isolated_pair"]
    assert block["bare_status"] == "in_gap"
    ref, = [p for s in full["shells"] for p in s["poles"] if abs(p["energy"][0]-6.1) < 1e-9]
    pole, = block["momenta"][0]["poles"]
    close(pole["energy"], ref["energy"])
    close(pole["tensor"], ref["tensor"])


def test_folded_chain_and_degenerate_group():
    c = direct(chain(4), 5)
    c["expansion"].update(momenta=[[.173], [-.327]])
    unfolded = glc.run(c)["isolated_pair"]["momenta"]
    j = c["model"]["bonds"][0]["J"]
    c["model"].update(sites=[dict(position=[i/2]) for i in range(2)],
                      bonds=[dict(a=0, b=1, delta=[0], J=j), dict(a=1, b=0, delta=[1], J=j)])
    c["expansion"].update(reference_axes=[[0, 0, 1]]*2, momenta=[[.346], [.5]])
    c["dynamics"]["probes"][0]["bond_indices"] = [0, 1]
    folded, edge = glc.run(c)["isolated_pair"]["momenta"]
    for p, ref in zip(folded["poles"], unfolded, strict=True):
        close(p["energy"], ref["poles"][0]["energy"])
    close(folded["total_tensor_series"], unfolded[0]["total_tensor_series"])
    pole, = edge["poles"]
    assert pole["multiplicity"] == 2
    close(pole["energy"], [5, 0, -.18, 0, 0])
    close(pole["tensor"], edge["total_tensor_series"])
    close([a[0][0][0] for a in pole["tensor"]], [.25, 0, -.045, 0, 0])


def test_reject_resonance_in_target_only():
    # A spin-one double and single connected by a local perturbation.
    c = dict(model=dict(sites=[dict(twice_spin=2, onsite=[[0, 0, 0], [0, 1, .2], [0, .2, 1]])]),
             expansion=dict(kind="ising", reference_axes=[[0, 0, 1]], order=1))
    with pytest.raises(RuntimeError, match="isolated pair resonance.*states 2 and 1"):
        glc.run(direct(c, 1))
    # One exterior pair lowers an intermediate spin's gap to zero.
    c = dict(model=dict(sites=[{}, {}, {}], field=[.1, 0, .5], bonds=[
        dict(a=i, b=j, delta=[0], J=[[0]*3, [0]*3, [0, 0, zz]])
        for i, j, zz in [(0, 1, -.2), (1, 2, -.5), (0, 2, -.5)]]),
        expansion=dict(kind="ising", reference_axes=[[0, 0, 1]]*3, order=1))
    with pytest.raises(RuntimeError, match="isolated pair resonance.*frozen exterior grade 2"):
        glc.run(direct(c, 1.5))
    c = neel(2)
    for e, match in [(4, "free-pair"), (3.5, "no isolated pair"), (0, "positive")]:
        with pytest.raises(ValueError, match=match):
            glc.run(direct(c, e))
    c["expansion"].update(two_particle=True)
    with pytest.raises(ValueError, match="conflicts"):
        glc.run(c)


def test_noncollinear_mixed_spin_cell():
    # Extract each physical pole of a general three-site cell via both paths.
    rng = random.Random(82716)

    def bond(a, b):
        return dict(a=a, b=b, delta=[0], J=[[rng.uniform(-.26, .26) for _ in range(3)]
                                           for _ in range(3)])

    spins = [(1, .93), (2, 1.2), (3, 1.3)]
    sites = [dict(twice_spin=n, position=[i/3], g=[[1, 0, 0], [0, 1, 0], [0, 0, z]])
             for i, (n, z) in enumerate(spins)]
    bonds = [bond(0, 1), bond(1, 2), bond(2, 0)]
    c = dict(model=dict(dimension=1, field=[.2, .17, 5.5], sites=sites, bonds=bonds),
             expansion=dict(kind="ising", reference_axes=[[0, 0, 1], [.6, 0, .8], [0, -.28, .96]],
                            order=4, two_particle=True, momenta=[[.16]]),
             observable=dict(kind="spin", direction=[1, 0, 0]),
             dynamics=dict(probes=[dict(kind="spin", direction=[0, 1, 0]),
                                   dict(kind="bond", tensor=bonds[0]["J"], bond_indices=[0])]))
    full = glc.run(c)
    poles = full.pair_bound_series([[.16]], cutoff=8)[0]["shells"][0]["poles"]
    assert len(poles) == 3
    for p in poles:
        result = glc.run(direct(c, p["energy"][0]))
        d, = result["isolated_pair"]["momenta"][0]["poles"]
        close(p["energy"], d["energy"])
        close(p["tensor"], d["tensor"])
        for key in ("energy_per_site", "observable_per_site"):
            assert result.series(key).coefficients == pytest.approx(full.series(key).coefficients)


def test_antibound_no_probes_and_zero_order():
    c = direct(chain(2), 3)
    c.pop("dynamics")
    c["model"]["bonds"][0]["J"][2][2] = 1
    for order in (0, 2):
        p = glc.run(c, order=order)["isolated_pair"]
        assert p["bare_status"] == "antibound" and "probes" not in p
        x, = p["momenta"][0]["poles"]
        close(x["energy"], [3, 0, (.6*math.cos(math.pi*.173))**2][:order+1])
        assert "tensor" not in x
    c["expansion"]["momenta"] = []
    real_space = glc.run(c)["isolated_pair"]
    assert real_space["momenta"] == [] and real_space["hamiltonian"] == p["hamiltonian"]


def test_compact_neel_with_frozen_sites():
    c = neel(3)
    # Isolate state compaction from the independent support selection.
    c["limits"].update(max_states=24, selection_rules=False)
    result = glc.run(c)
    data = result["isolated_pair"]
    assert result["compact_states"] and data["compact_solves"] and not data["full_solves"]
    info = data["ising_support"]
    assert info["compact_frozen_solves"] and not info["full_frozen_solves"]
    assert data["largest_cluster_states"] <= 24
    # Forcing complete products must respect the same explicit limit.
    for switch in ("compact_states", "reference_certificate"):
        cfg = copy.deepcopy(c)
        cfg["limits"][switch] = False
        with pytest.raises(RuntimeError, match="max_states"):
            glc.run(cfg)
    c["limits"].update(max_states=256, compact_states=False)
    full = glc.run(c)
    assert full["isolated_pair"]["largest_cluster_states"] > 24
    for name in result.series_names:
        assert result.series(name).coefficients == pytest.approx(full.series(name).coefficients)


def test_distant_resonance_is_screened_before_pruning():
    # At order one the compact walk cannot reach level four. Its degeneracy
    # with the double must still be detected via level three.
    h = [[0.]*5 for _ in range(5)]
    for i, value in enumerate([0, 1, 3, 4, 3]):
        h[i][i] = value
    h[2][3] = h[3][2] = h[3][4] = h[4][3] = .3
    c = dict(model=dict(sites=[dict(twice_spin=4, onsite=h)]),
             expansion=dict(kind="ising", reference_axes=[[0, 0, 1]], order=1,
                            isolated_pair=dict(bare_energy=3)))
    for compact in (True, False):
        c["limits"] = dict(compact_states=compact)
        with pytest.raises(RuntimeError, match="isolated pair resonance.*states 2 and 4"):
            glc.run(c)
    # With insufficient room for the required full test, refuse the solve.
    c["limits"] = dict(max_states=3)
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(c)
    # A disconnected degeneracy is harmless after full component screening.
    h[3][4] = h[4][3] = 0
    c["limits"]["max_states"] = 5
    result = glc.run(c)
    assert result["isolated_pair"]["full_solves"] and not result["compact_states"]


def test_compact_conserving_shell_retains_off_shell_hops():
    # Conservation allows the double to split into two separated singles.
    # A radius-zero shortcut would miss the entire second-order dispersion.
    c = direct(graded["axial"](12), 8)
    c["limits"]["max_states"] = 80
    s = glc.run(c)["isolated_pair"]
    assert s["compact_solves"] and not s["full_solves"]
    assert s["largest_cluster_states"] <= 80
    for pt in s["momenta"]:
        pole, = pt["poles"]
        x = math.cos(math.pi*pt["q"][0])**2
        close(pole["energy"], [8, 0, -2*x] + [0]*10)
        close([a[0][0][0] for a in pole["tensor"]], [1, 0, -x] + [0]*10)


@pytest.mark.parametrize("prune", [True, False])
def test_compact_lower_projector_and_large_probe_jump(prune):
    # Grade-three is below the double. The probe has a four-level jump,
    # and the local perturbation makes paths crossing the lower projector.
    h = [[0.]*5 for _ in range(5)]
    for i, value in enumerate([0, 1.2, 1.9, .8, 2.8]):
        h[i][i] = value
    for i in range(4):
        h[i][i+1], h[i+1][i] = [.08, .05], [.08, -.05]
    probe = [[0.]*5 for _ in range(5)]
    probe[0][4], probe[4][0] = [0, 1], [0, -1]
    c = dict(model=dict(sites=[dict(twice_spin=4, onsite=h)]),
             expansion=dict(kind="ising", reference_axes=[[0, 0, 1]], order=5,
                            isolated_pair=dict(bare_energy=1.9)),
             dynamics=dict(probes=[dict(kind="onsite", matrices=[probe]),
                                   dict(kind="spin", direction=[0, 1, 0])]),
             limits=dict(pair_probe_pruning=prune))
    reduced = glc.run(c)["isolated_pair"]
    assert reduced["compact_solves"] and not reduced["full_solves"]
    c["limits"].update(compact_states=False)
    full = glc.run(c)["isolated_pair"]
    assert full["full_solves"]
    for x, y in zip(reduced["probes"], full["probes"], strict=True):
        a, = x["transition_amplitudes"]
        b, = y["transition_amplitudes"]
        close(a["coefficients"], b["coefficients"])
    close(reduced["momenta"][0]["total_tensor_series"], full["momenta"][0]["total_tensor_series"])


def test_pair_flip_support_in_translated_cell():
    c = neel(3, [[.17, -.23], [1, 0]])
    c["symmetry"] = dict(enabled=False)
    c["limits"]["max_states"] = 256
    # Bond-dependent complex pair creation and hopping in the local frames.
    for j, bond in enumerate(c["model"]["bonds"]):
        bond["J"] = [[.4+.1*j, .09, 0], [-.12, .3-.05*j, 0], [0, 0, 1]]
    fast = glc.run(c)
    c["limits"]["selection_rules"] = False
    full = glc.run(c)
    for key in ("cluster_count", "response_clusters"):
        assert fast["isolated_pair"][key] < full["isolated_pair"][key]
    for name in full.series_names:
        close(list(fast.series(name).coefficients), list(full.series(name).coefficients))
    for a, b in zip(fast["isolated_pair"]["momenta"], full["isolated_pair"]["momenta"], strict=True):
        for x, y in zip(a["poles"], b["poles"], strict=True):
            close(x["tensor"], y["tensor"])


@pytest.mark.parametrize("diagonal", [True, False])
def test_flip_support_chain_and_probe_fallback(diagonal):
    c = direct(chain(5), 5)
    c["model"]["bonds"][0]["J"] = [[-.37, .15, 0], [.07, -.51, 0], [0, 0, -1]]
    if diagonal:
        c["dynamics"]["probes"] = [dict(kind="spin", direction=[0, 0, 1])]
    fast = glc.run(c)["isolated_pair"]
    c["limits"]["selection_rules"] = False
    full = glc.run(c)["isolated_pair"]
    assert fast["cluster_count"] < full["cluster_count"]
    if diagonal:
        assert fast["response_clusters"] < full["response_clusters"]
    else:
        assert fast["response_clusters"] == full["response_clusters"]
    for key in ("tensor", "energy"):
        close(fast["momenta"][0]["poles"][0][key], full["momenta"][0]["poles"][0][key])
    # A term flipping a single endpoint invalidates the Hamiltonian rule.
    c["model"]["bonds"][0]["J"][0][2] = .013
    a = glc.run(c, order=3)["isolated_pair"]
    c["limits"]["selection_rules"] = True
    b = glc.run(c, order=3)["isolated_pair"]
    assert a["cluster_count"] == b["cluster_count"]
    assert a["response_clusters"] == b["response_clusters"]


@pytest.mark.parametrize("rules", [True, False])
def test_flip_support_requires_isolation(rules):
    # Every edge flips two sites and belongs to the shell. Four reversals
    # have the same energy as a pair, however, so the calculation must fail.
    bonds = [dict(a=i, b=j, delta=[0], J=[[.2, 0, 0], [0, -.2, 0], [0, 0, -1]])
             for i in range(4) for j in range(i+1, 4)]
    c = dict(model=dict(sites=[{}]*4, field=[0, 0, 1], bonds=bonds),
             expansion=dict(kind="ising", reference_axes=[[0, 0, 1]]*4, order=3),
             limits=dict(selection_rules=rules))
    with pytest.raises(RuntimeError, match="isolated pair resonance.*frozen exterior"):
        glc.run(direct(c, 4))
