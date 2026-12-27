"""Selection rules for open one-particle paths in the local expansion."""
from itertools import product

import pytest

import glc


def compare(request):
    """Compare every coefficient, including keys absent on one path."""
    baseline = dict(request, limits={**request.get("limits", {}), "endpoint_symmetry": False})
    full = glc.run(baseline)
    result = glc.run(request)
    skipped = result["pruned_endpoint_clusters"]
    assert full["pruned_endpoint_clusters"] == 0
    assert result["cluster_count"] + skipped == full["cluster_count"]
    assert result["pruned_bridge_clusters"] == full["pruned_bridge_clusters"] + skipped
    assert result["excitation_flavors"] == full["excitation_flavors"]
    assert result.series_names == full.series_names
    for key in full.series_names:
        assert result.series(key).coefficients == pytest.approx(
            full.series(key).coefficients, abs=2e-13, rel=2e-13)
    a, b = result.hopping, full.hopping
    zeros = (0j,) * (result["computed_order"] + 1)
    for key in a.keys() | b.keys():
        assert a.get(key, zeros) == pytest.approx(b.get(key, zeros), abs=2e-13, rel=2e-13)
    return result


def square(order, permutation, symmetry):
    cell = glc.unit_cell([1, 0], [0, 1])
    sites = [cell.add_site(x) for x in ([0, 0], [0, .5], [.5, .5], [.5, 0])]
    a, b, c, d = sites
    model = glc.model(cell, spin=.5)
    for i in range(4):
        model.add_exchange(sites[i], sites[(i + 1) % 4], [0, 0], 1)
    for left, right, shift in [([c, d], [a, b], [1, 0]), ([b, c], [a, d], [0, 1])]:
        for u, v in product(left, right):
            model.add_exchange(u, v, shift, 1)
    calc = glc.local_product(model, blocks=[[sites[i] for i in permutation]], order=order,
                             symmetry=symmetry)
    calc.add_excitations()
    return calc.request()


@pytest.mark.parametrize("permutation,symmetry", [
    ([0, 1, 2, 3], False), ([2, 0, 3, 1], glc.has_spglib),
])
def test_distinct_double_swaps_and_loops(permutation, symmetry):
    # Each straight run has a reflection that moves two pairs at once.
    # A corner breaks it. A closed square must survive growth from a path.
    r = compare(square(4, permutation, symmetry))
    assert r["cluster_count"] == 9
    assert r["pruned_endpoint_clusters"] == 72
    assert r.series("energy_per_site").coefficients[4] == pytest.approx(-451 / 387072)
    for i in range(3):
        assert r.hopping[i, i, (0, 0, 0)][4] == pytest.approx(-329887 / 6531840)


def test_hopping_survives_local_selection():
    # The first dispersive harmonic needs both directions on the support.
    r = glc.run(square(5, [0, 1, 2, 3], glc.has_spglib))
    assert r["cluster_count"] == 17
    for i in range(3):
        for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            assert r.hopping[i, i, (x, y, 0)] == pytest.approx(
                [0] * 5 + [-53 / 2073600], abs=1e-14, rel=1e-13)


def dimer(spin=.5, perturb=0):
    block = glc.Block()
    l = block.add_spin(spin, [0, 0])
    r = block.add_spin(spin, [0, .5])
    block.add_exchange(l, r, 1)
    model = glc.Model()
    v = model.add_site(block)
    for i, j in product((l, r), repeat=2):
        model.add_exchange(v[i], v[j], [1], 1 + (perturb if (i, j) == (l, r) else 0))
    return model


@pytest.mark.parametrize("spin", [.5, 1])
def test_total_spin_sum(spin):
    # Opposite vacuum characters for half-integer and integer spins.
    # Isolate the endpoint rule so that earlier occupation pruning cannot
    # remove the paths whose counts this test checks.
    r = compare(dimer(spin).request(order=3, excitations=True, limits={"occupation_bound": False}))
    assert r["cluster_count"] == 1
    assert r["pruned_endpoint_clusters"] == 2
    for a in range(3):
        assert r.hopping[a, a, (0, 0, 0)] == pytest.approx([1, 0, 0, 0], abs=1e-13)


def test_total_spin_occupation_precedes_endpoints():
    # Neither end of T_i.T_j can put a singlet into the triplet sector.
    # The one retained bond is unreachable even with endpoint pruning off.
    request = dimer().request(order=3, excitations=True)
    r = compare(request)
    assert r["occupation_bound"]["applied"]
    assert r["occupation_bound"]["skipped_graphs"] == 1
    assert r["pruned_endpoint_clusters"] == r["cluster_count"] == 0
    full = glc.run(dict(request, limits={"occupation_bound": False, "endpoint_symmetry": False}))
    assert full["cluster_count"] == 3
    assert r.hopping.keys() == full.hopping.keys()
    for key, row in r.hopping.items():
        assert row == pytest.approx(full.hopping[key], abs=1e-13)
    for name in full.series_names:
        assert r.series(name).coefficients == pytest.approx(full.series(name).coefficients, abs=1e-13)


@pytest.mark.parametrize("delta", [2**-52, -.2])
def test_weak_breaking_in_grouped_sum(delta):
    r = compare(dimer(perturb=delta).request(order=2, excitations=True))
    assert r["pruned_endpoint_clusters"] == 0
    assert r["cluster_count"] == 2
    if abs(delta) > .1:
        assert abs(r.hopping[0, 0, (1, 0, 0)][1]) == pytest.approx(abs(delta) / 4)


def test_no_support_needed_at_first_order():
    r = compare(dimer().request(order=1, excitations=True))
    assert r["cluster_count"] == 0
    assert r["computed_order"] == 1
    assert r.series("energy_per_site").coefficients == pytest.approx([-.375, 0])


def local_chain(left="x", right="x", shift=1, *, center=3):
    m = glc.Model()
    # Reversal exchanges rows 0 and 2. It preserves x but breaks y.
    a = m.add_local([[1, 0, -1], [0, center, 0], [-1, 0, 1]],
                    {"x": [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                     "y": [[0, 1j, 0], [-1j, 0, 0], [0, 0, 0]]})
    m.add_product(a, left, a, right, [shift])
    return m, a


@pytest.mark.parametrize("left,right,count", [("x", "x", 2), ("x", "y", 3),
                                                ("y", "x", 3), ("y", "y", 4)])
@pytest.mark.parametrize("shift", [1, -1])
def test_local_matrix_checks_both_ends(left, right, count, shift):
    m, _ = local_chain(left, right, shift)
    r = compare(m.request(order=4, excitations=True))
    assert r["cluster_count"] == count
    if count == 2:
        # A localized defect can still have a nontrivial self energy.
        assert r.hopping[0, 0, (0, 0, 0)] == pytest.approx([2, 0, 4/3, 0, 8/27])


@pytest.mark.parametrize("center", [2, 3])
def test_all_retained_characters_required(center):
    m, _ = local_chain(center=center)
    r = compare(m.request(order=3, excitations=True, excitation_levels=[[1, 2]]))
    assert r["pruned_endpoint_clusters"] == 0
    assert max(abs(v[1]) for k, v in r.hopping.items() if k[2][0]) > 1


def test_sub_roundoff_symmetry_breaking():
    m, _ = local_chain()
    # Orientation and remote name agree. The binary sum of the left
    # factors fails the test even when adding the terms in floating point
    # would leave the larger real matrix entries unchanged.
    request = m.request(order=3, excitations=True)
    request["model"]["sites"][0]["operators"]["part"] = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    request["model"]["products"].append(dict(a=0, b=0, left="part", right="x",
                                            delta=[1], coefficient=1e-25))
    assert compare(request)["cluster_count"] == 2


def test_resonance_still_refused():
    request = square(1, [0, 1, 2, 3], False)
    request["expansion"]["excitation_levels"] = [list(range(4, 11))]
    for enabled in [False, True]:
        with pytest.raises(RuntimeError, match="resonance in sector 1"):
            glc.run(dict(request, limits={"endpoint_symmetry": enabled}))


@pytest.mark.parametrize("graphs", [False, True])
def test_inequivalent_blocks_and_ordered_ends(graphs):
    # On one type of block reversal protects the excitation. The
    # alternating two-state block can carry a hop across it.
    m = glc.Model()
    a = m.add_local([[1, 0, -1], [0, 3, 0], [-1, 0, 1]],
                    {"x": [[0, 1, 0], [1, 0, 1], [0, 1, 0]]})
    b = m.add_local([[0, 0], [0, 2.25]], {"y": [[0, 1j], [-1j, 0]]})
    m.add_product(a, "x", b, "y", [0], .5)
    m.add_product(a, "x", b, "y", [-1], -.25)
    r = compare(m.request(order=4, excitations=True, limits={"local_graphs": graphs}))
    assert r["pruned_endpoint_clusters"] > 0
    assert abs(r.hopping[1, 1, (1, 0, 0)][2]) > .01


def test_distinct_translations_cannot_cancel():
    m, a = local_chain("y", "y")
    m.add_product(a, "y", a, "y", [2], -1)
    r = compare(m.request(order=3, excitations=True))
    assert r["pruned_endpoint_clusters"] == 0


@pytest.mark.parametrize("options", [
    {"probes": [dict(kind="spin")], "excitations": True},
    {"two_particle": True}, {"kind": "high_temperature"}, {},
    {"excitations": True, "limits": {"selection_rules": False}},
])
def test_other_observables_and_unrestricted_path(options):
    r = glc.run(dimer().request(order=2, **options))
    assert r["pruned_endpoint_clusters"] == 0
