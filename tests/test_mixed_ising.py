"""Independent interaction and induced-site expansions for general Ising vacua."""
import math

import pytest

import glc


def energy(result):
    return result.series("energy_per_site").coefficients


def chain(spins):
    # Two different quantization directions, both mixed terms on each bond,
    # complex matrix elements and a net transverse field on each sublattice.
    return dict(model=dict(dimension=1, field=[.017, .031, .056],
                           sites=[dict(spin=spins[0]), dict(spin=spins[1])],
                           bonds=[
                               dict(a=0, b=1, delta=[0],
                                    J=[[.09,.02,.11],[-.17,.18,.04],[-1,.13,-.42]]),
                               dict(a=1, b=0, delta=[1],
                                    J=[[.15,.03,-.7],[.03,.05,.16],[-.17,.1,-.2]])]),
                expansion=dict(kind="ising", reference_axes=[[0,0,1],[.8,0,.6]], order=4))


@pytest.mark.parametrize("spins", [(.5,.5), (.5,1), (1,.5), (1,1)])
def test_mixed_endpoint_order_and_compact_graphs(spins):
    cfg = chain(spins)
    answer = glc.run(cfg)
    assert answer["algorithm"] == "sites" and answer["compact_states"]
    assert not answer["site_pair_creation_bound"]
    for controls in (dict(compact_states=False), dict(site_graphs=False),
                     dict(kernel_cache_bytes=0), dict(reference_certificate=False)):
        fixed = glc.run(dict(cfg, limits=controls))
        assert energy(fixed) == pytest.approx(energy(answer), abs=1e-13, rel=1e-12)
    cfg["expansion"]["algorithm"] = "clusters"
    control = glc.run(cfg)
    assert control["algorithm"] == "clusters"
    assert energy(control) == pytest.approx(energy(answer), abs=1e-13, rel=1e-12)


def test_off_diagonal_probe_keeps_interaction_default():
    cfg = chain((1, .5))
    cfg["observable"] = dict(kind="spin", direction=[.7, .4, .1])
    control = glc.run(cfg)
    assert control["algorithm"] == "clusters"
    cfg["expansion"]["algorithm"] = "sites"
    actual = glc.run(cfg)
    assert actual.series("observable_per_site").coefficients == pytest.approx(
        control.series("observable_per_site").coefficients, abs=1e-13, rel=1e-12)


def test_environment_does_not_remove_transverse_field():
    # With z-x and x-z interactions an aligned environment produces a
    # transverse field. Opposite signs cancel it even on an isolated support.
    for sign in (1, -1):
        m = glc.model()
        a = m.add_spin(.5)
        m.add_exchange(a, a, [1], [[0,0,.4],[0,0,0],[sign*.4,0,-1]])
        r = glc.ising(m, axes=[[0,0,1]], order=6).run()
        assert energy(r)[2] == pytest.approx(-(.4*(1+sign)/4)**2)
        if sign < 0:
            assert energy(r)[1:] == pytest.approx([0]*6)
            assert r["largest_cluster_states"] == 1


def test_onsite_vertices_and_higher_rank_transitions():
    # Equal reference costs do not imply equal perturbation operators.
    m = glc.model()
    for t in (.2, .7):
        a = m.add_spin(1)
        m.set_onsite(a, [[0,0,t],[0,1,0],[t,0,2]])
    cfg = glc.ising(m, axes=[[0,0,1]]*2, order=4).request()
    r = glc.run(cfg)
    assert "site_level_bound" not in r
    assert energy(r) == pytest.approx([0,0,-(.2**2+.7**2)/4,0,(.2**4+.7**4)/16])
    assert energy(r) == pytest.approx(energy(glc.run(dict(cfg, limits=dict(kernel_cache_bytes=0)))))
    with pytest.raises(ValueError, match="site_level_bound"):
        glc.run(dict(cfg, limits=dict(site_level_bound=True, require_site_certificate=True)))


def test_tilted_unequal_spin_ladder():
    cfg = chain((1.5,2))
    cfg["model"]["sites"][0]["g"] = [[1,.1,.2],[-.11,1,.06],[.14,0,2]]
    cfg["expansion"]["reference_axes"][1] = [.48,.64,.6]
    capped = glc.run(cfg)
    assert capped["site_level_bound"]["max_indexed_level"] == [2,2]
    assert capped["site_level_bound"]["physical_twice_spin"] == [3,4]
    assert capped["reference_screening"]["full_diagonal_clusters"] == 0
    for options in (dict(compact_states=False), dict(site_level_bound=False)):
        full = glc.run(dict(cfg, limits=options))
        assert "site_level_bound" not in full
        assert energy(capped) == pytest.approx(energy(full), abs=1e-13, rel=1e-12)
    odd = glc.run(cfg, order=5)
    assert energy(odd)[:5] == pytest.approx(energy(capped))
    full = glc.run(dict(cfg, limits=dict(site_level_bound=False)), order=5)
    assert energy(odd) == pytest.approx(energy(full), abs=1e-13, rel=1e-12)
    large = chain((50.5,100))
    result = glc.run(dict(large, limits=dict(max_states=3**4)))
    assert result["site_level_bound"]["physical_twice_spin"] == [101,200]
    assert result["site_level_bound"]["max_indexed_level"] == [2,2]
    assert result["largest_cluster_states"] <= 3**4
    assert all(math.isfinite(c) for c in energy(result))
    with pytest.raises(ValueError, match="compact site"):
        glc.run(dict(large, limits=dict(site_level_bound=False)))


def test_opposing_longitudinal_bond_uses_full_screen():
    cfg = chain((1.5,2))
    cfg["model"]["bonds"][0]["J"][2] = [.01,.02,.03]
    a = glc.run(cfg)
    assert "site_level_bound" not in a
    assert energy(a) == pytest.approx(energy(glc.run(dict(cfg, limits=dict(compact_states=False)))))
    with pytest.raises(ValueError, match="site_level_bound"):
        glc.run(dict(cfg, limits=dict(site_level_bound=True, require_site_certificate=True)))


@pytest.mark.skipif(not glc.has_spglib, reason="symmetry disabled")
def test_bounded_spin_space_and_cache():
    cfg = chain((2,2))
    cfg["model"]["sites"][1]["position"] = [.5,0,0]
    cfg["model"]["lattice"] = [[1,0,0],[0,2,0],[0,0,3]]
    sym = dict(enabled=True, action="spin_space", antiunitary=True)
    expected = glc.run(cfg)
    cfg["symmetry"] = sym
    assert glc.symmetry(cfg)["operations"]
    actual = glc.run(cfg, threads=2 if glc.has_openmp else 1)
    assert energy(actual) == pytest.approx(energy(expected))


def test_mixed_site_hopping():
    # Large field separates the one-particle level from all higher levels.
    cfg = chain((.5,.5))
    cfg["model"]["field"] = [.2,.03,2.]
    cfg["expansion"].update(excitations=True, order=3)
    bond = glc.run(cfg)
    assert bond["algorithm"] == "clusters"
    cfg["expansion"]["algorithm"] = "sites"
    site = glc.run(cfg)
    assert energy(site) == pytest.approx(energy(bond))
    for q in ([[0]], [[.23]], [[.5]]):
        assert site.spectrum(q)[0]["energies"] == pytest.approx(bond.spectrum(q)[0]["energies"])
