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


def test_off_diagonal_probe_defaults_to_sites():
    cfg = chain((1, .5))
    cfg["observable"] = dict(kind="spin", direction=[.7, .4, .1])
    actual = glc.run(cfg)
    assert actual["algorithm"] == "sites"
    cfg["expansion"]["algorithm"] = "clusters"
    control = glc.run(cfg)
    assert control["algorithm"] == "clusters"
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


@pytest.mark.parametrize("probe", [False, True])
def test_opposing_longitudinal_bond_uses_physical_corners(probe):
    cfg = measured() if probe else chain((1.5, 2))
    cfg["model"]["bonds"][0]["J"][2] = [.01,.02,.03]
    auto = glc.run(cfg)
    assert auto["site_level_bound"]["max_indexed_level"] == [2, 2]
    check_corners(auto)
    strict = glc.run(dict(cfg, limits=STRICT))
    assert auto["series"] == strict["series"]
    for limits in (dict(compact_states=False), dict(site_level_bound=False,
                       reference_certificate=False), dict(kernel_cache_bytes=0)):
        other = glc.run(dict(cfg, limits=limits))
        if probe:
            close_measured(other, auto)
        else:
            assert energy(other) == pytest.approx(energy(auto), rel=2e-11, abs=1e-13)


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
    site = glc.run(cfg)
    assert site["algorithm"] == "sites"
    cfg["expansion"]["algorithm"] = "clusters"
    bond = glc.run(cfg)
    assert bond["algorithm"] == "clusters"
    assert energy(site) == pytest.approx(energy(bond))
    for q in ([[0]], [[.23]], [[.5]]):
        assert site.spectrum(q)[0]["energies"] == pytest.approx(bond.spectrum(q)[0]["energies"])


STRICT = dict(site_level_bound=True, require_site_certificate=True)


def measured(spins=(1.5, 2), n=4):
    cfg = chain(spins)
    cfg["expansion"].update(algorithm="sites", order=n)
    cfg["model"]["mu_b"] = .75
    cfg["model"]["sites"][0]["position"] = [0]
    cfg["model"]["sites"][1].update(position=[.5], g=[[1,0,0],[0,1,0],[.8,0,.6]])
    cfg["observable"] = dict(kind="moment", direction=[0,0,1], weights=[-.5,1.25])
    return cfg


def close_measured(a, b):
    for k in ("observable_per_cell", "energy_per_cell"):
        assert a.series(k).coefficients == pytest.approx(
            b.series(k).coefficients, abs=2e-12, rel=2e-11)


@pytest.mark.parametrize("kind", ["moment", "spin", "bond", "tensors"])
@pytest.mark.parametrize("order", [3, 4, 5])
def test_bounded_ising_insertions(kind, order):
    cfg = measured(n=order)
    # Noncollinear fields, mixed exchange, complex matrices, unequal ladder
    # amplitudes, and endpoints on both sides of an open support.
    if kind == "spin":
        cfg["observable"] = dict(kind="spin", direction=[.8,0,.6], weights=[0,-.75])
    elif kind in ("bond", "tensors"):
        q = [[0,0,0],[0,0,0],[.8,0,.6]]
        cfg["observable"] = (dict(kind="bond", bond_indices=[0], tensor=q) if kind=="bond"
                             else dict(kind="bond", bond_indices=[1,0],
                                       tensors=[[[0,0,-.8],[0,0,0],[0,0,-.6]],q]))
    fast = glc.run(cfg, threads=1)
    assert fast["site_level_bound"]["max_indexed_level"] == [order//2]*2
    assert fast["site_level_bound"]["full_multiplet_screen"]
    assert fast["compact_states"] and fast["reference_screening"]["full_diagonal_clusters"] == 0
    strict = glc.run(dict(cfg, limits=STRICT), threads=2 if glc.has_openmp else 1)
    assert strict["series"] == fast["series"]
    controls = [dict(site_level_bound=False)]
    if order == 3:
        controls.extend([dict(compact_states=False), dict(site_graphs=False)])
    for options in controls:
        ctrl = glc.run(dict(cfg, limits=options))
        assert "site_level_bound" not in ctrl
        close_measured(fast, ctrl)
    if order == 3:
        cfg["expansion"]["algorithm"] = "clusters"
        close_measured(fast, glc.run(cfg))


@pytest.mark.parametrize("kind", ["spin", "moment", "bond", "onsite"])
@pytest.mark.parametrize("arithmetic", ["floating","quad"])
def test_bounded_ising_large(kind, arithmetic, tmp_path):
    if arithmetic == "quad" and not glc.has_quad:
        pytest.skip("requires quad")
    cfg = measured((100, 50.5))
    cfg["expansion"]["arithmetic"] = arithmetic
    cfg["limits"] = dict(max_states=3**4, max_local_workspace_bytes=2<<20)
    if kind == "spin":
        cfg["observable"] = dict(kind="spin", direction=[0,0,-1], weights=[1,0])
    elif kind == "bond":
        cfg["observable"] = dict(kind="bond", bond_indices=[0],
                                 tensor=[[0,0,0],[0,0,0],[.8,0,.6]])
    elif kind == "onsite":
        cfg["observable"] = dict(kind="onsite",matrices=[
            [[int(i==j)*(1-i) for j in range(n)] for i in range(n)] for n in [201,102]])
        cfg["expansion"]["reference_axes"][1] = [0,0,1]
        cfg["model"]["bonds"][1]["J"][2][2] = -.7
    fast = glc.run(cfg)
    # Automatic must select sites before allocating full physical probe matrices.
    implicit = dict(cfg, expansion={k: v for k, v in cfg["expansion"].items() if k != "algorithm"})
    auto = glc.run(implicit)
    assert auto["algorithm"] == "sites"
    assert auto["site_level_bound"] == fast["site_level_bound"]
    close_measured(auto, fast)
    assert fast["site_level_bound"]["physical_twice_spin"] == [200,101]
    assert fast["site_level_bound"]["max_indexed_level"] == [2,2]
    assert fast["largest_cluster_states"] <= 3**4
    expected = {"spin": -100, "moment": .75*(-50+1.25*50.5), "bond": 5050, "onsite": 2}
    assert fast.series("observable_per_cell").coefficients[0] == pytest.approx(expected[kind])
    fast.save(tmp_path / "result.json")
    close_measured(fast, glc.Result.load(tmp_path / "result.json"))
    if arithmetic == "floating" and glc.has_spglib:
        assert glc.symmetry(cfg)["verified_operations"] >= 1
        close_measured(fast, glc.run(cfg, symmetry=True))


@pytest.mark.parametrize("kind", ["spin","moment","bond","onsite","pair"])
def test_bounded_ising_no_silent_projection(kind):
    cfg = measured()
    if kind == "spin":
        cfg["observable"] = dict(kind="spin", direction=[1e-25,0,1], weights=[1,0])
    elif kind == "moment":
        cfg["model"]["sites"][0]["g"] = [[1,0,0],[0,1,0],[0,1e-25,1]]
    elif kind == "bond":
        cfg["observable"] = dict(kind="bond", bond_indices=[0],
                                 tensor=[[0,0,0],[0,0,0],[.8,1e-25,.6]])
    else:
        # The transverse matrix entry involves only omitted levels.
        cfg["expansion"]["reference_axes"][1] = [0,0,1]
        cfg["model"]["bonds"][1]["J"][2][2] = -.7
        def hidden(n):
            x = [[0]*n for _ in range(n)]
            x[-1][-2] = x[-2][-1] = .3
            return x
        cfg["observable"] = (dict(kind="onsite", matrices=[hidden(4),hidden(5)]) if kind=="onsite"
                             else dict(kind="bond", bond_indices=[0], matrices=[hidden(20)]))
    with pytest.raises(ValueError, match="site_level_bound"):
        glc.run(dict(cfg, limits=STRICT))
    auto = glc.run(cfg)
    assert "site_level_bound" not in auto
    close_measured(auto, glc.run(dict(cfg, limits={"site_level_bound":False})))


def test_bounded_ising_reference_and_budget():
    # Reversing both spins restores the vacuum energy outside the level
    # index. The proof must fail before a restricted diagonal is accepted.
    m = glc.model()
    a,b = m.add_spin(2),m.add_spin(2,[.5])
    m.add_exchange(a,b,[0],[[.2,0,0],[0,-.2,0],[0,0,-1]])
    c = glc.ising(m, axes=[[0,0,1]]*2, order=3, algorithm="sites")
    c.add_observable("m", glc.spin("z"))
    with pytest.raises(RuntimeError, match="site reference certificate failed"):
        glc.run(dict(c.request(), limits=STRICT))
    # Automatic mode must repeat the original full screen. The degenerate
    # partner is unreachable at this order and the ordinary solver accepts it.
    auto = c.run()
    assert "site_level_bound" not in auto
    assert auto["reference_screening"]["full_diagonal_clusters"] > 0
    close_measured(auto, glc.run(dict(c.request(), limits={"site_level_bound": False})))
    cfg = measured((4, 4))
    cfg["limits"] = dict(max_local_workspace_bytes=100_000)
    assert glc.run(cfg)["site_level_bound"]["full_multiplet_screen"]
    # Fail before allocating the full zero bond source on a retry or opt-out.
    cfg["observable"] = dict(kind="spin",direction=[1,0,0])
    with pytest.raises((ValueError,RuntimeError), match="max_local_workspace_bytes"):
        glc.run(cfg)
    if glc.has_spglib:
        with pytest.raises((ValueError,RuntimeError), match="max_local_workspace_bytes"):
            glc.symmetry(cfg)


@pytest.mark.parametrize("order", [0, 1, 2, 6, 12])
@pytest.mark.parametrize("arithmetic,spin", [("floating", 100.5), ("quad", 1000.5)])
def test_longitudinal_insertion_in_tilted_field(order, arithmetic, spin):
    # Exact single-spin expectation S/sqrt(1 + lambda**2/4). The two
    # transverse components make the local Hamiltonian complex.
    if arithmetic == "quad" and not glc.has_quad:
        pytest.skip("requires quad")
    m = glc.model(field=[.3, -.4, 1.])
    m.add_spin(spin)
    c = glc.ising(m, axes=[[0, 0, 1]], order=order, algorithm="sites", arithmetic=arithmetic)
    c.add_observable("z", glc.spin("z"))
    r = c.run(threads=1)
    assert r["site_level_bound"]["max_indexed_level"] == max(1, order//2)
    expected = [0. if n % 2 else spin*math.comb(n, n//2)*(-1/16)**(n//2)
                for n in range(order+1)]
    assert r.expectation("z").coefficients == pytest.approx(expected, abs=1e-11, rel=1e-11)


def check_corners(result):
    screening = result["reference_screening"]
    assert sum(screening.values()) == result["kernel_batching"]["evaluated_kernels"]
    assert result["ising_corner_clusters"] == screening["certified_clusters"] > 0
    assert screening["full_diagonal_clusters"] == 0


def signed_chain(spin, order, scale=1., field=0.):
    # Stable ferromagnetic Ising chain with a frustrating next-nearest
    # neighbour. Each translated self-link contributes two boundary terms.
    m = glc.model(field=[.11*scale, .03*scale, field*scale], mu_b=1)
    a = m.add_spin(spin)
    for r, j in [(1, -1.), (2, .17)]:
        tensor = [[.42,.13,-.12], [-.04,.2,.09], [.02,.04,j]]
        m.add_exchange(a, a, [r], [[scale*x for x in row] for row in tensor])
    return glc.ising(m, axes=[[0, 0, 1]], algorithm="sites", order=order).request()


@pytest.mark.parametrize("spin,order", [(1, 5), (1.5, 4), (2, 3), (3.5, 5)])
@pytest.mark.parametrize("arithmetic", ["floating", "quad"])
def test_signed_corners_against_full_chain(spin, order, arithmetic):
    if arithmetic == "quad" and not glc.has_quad:
        pytest.skip("quad disabled")
    cfg = signed_chain(spin, order)
    cfg["expansion"]["arithmetic"] = arithmetic
    r = glc.run(dict(cfg, limits=STRICT))
    check_corners(r)
    assert r["site_level_bound"]["max_indexed_level"] == min(order//2, 2*spin)
    for limits in (dict(site_level_bound=False, require_site_certificate=True),
                   dict(compact_states=False), dict(site_graphs=False),
                   dict(selection_rules=False, kernel_cache_bytes=0)):
        alt = glc.run(dict(cfg, limits=limits), threads=2 if glc.has_openmp else 1)
        assert energy(alt) == pytest.approx(energy(r), abs=3e-13, rel=3e-11)
        if limits.get("require_site_certificate"):
            check_corners(alt)
            assert "site_level_bound" not in alt
    if arithmetic == "floating":
        graphs = dict(cfg, expansion=dict(cfg["expansion"], algorithm="abstract_graphs"))
        other = glc.run(graphs)
        assert energy(other) == pytest.approx(energy(r), abs=3e-13, rel=3e-11)


@pytest.mark.parametrize("scale", [1.e-8, 1., 1.e8])
def test_signed_large_spin_same_levels_and_units(scale):
    cfg = signed_chain(300, 4, scale)
    cfg["observable"] = dict(kind="spin", direction=[0, 0, 1])
    cfg["limits"] = dict(STRICT, max_states=3**4)
    result = glc.run(cfg)
    check_corners(result)
    assert result["site_level_bound"]["max_indexed_level"] == 2
    base = glc.run(dict(signed_chain(300, 4), observable=cfg["observable"]))
    assert [v/scale for v in energy(result)] == pytest.approx(energy(base), rel=2e-11, abs=1e-10)
    assert result.series("observable_per_cell").coefficients == pytest.approx(
        base.series("observable_per_cell").coefficients, rel=2e-11, abs=1e-12)
    with pytest.raises(RuntimeError, match="max_states"):
        glc.run(dict(cfg, limits=dict(STRICT, max_states=3**4-1)))


@pytest.mark.parametrize("extra", [0., -1.e-4, 1.e-15])
def test_signed_collective_corner_outside_index(extra):
    # In this isolated dimer a full reversal of both spins is tied, lower,
    # or numerically unresolved even though every single-site cost is positive.
    m = glc.model(mu_b=1)
    a = m.add_spin(2, field=[.1, 0, -.2])
    b = m.add_spin(2, field=[0, .1, .2+extra])
    m.add_exchange(a, b, [0], -1.)
    cfg = glc.ising(m, axes=[[0, 0, 1]]*2, order=3, algorithm="sites").request()
    if extra < 0:
        with pytest.raises(ValueError, match="unstable Ising reference"):
            glc.run(cfg)
        cfg["expansion"]["reference_branch"] = "formal"
    with pytest.raises(RuntimeError, match="certificate failed on 2 sites"):
        glc.run(dict(cfg, limits=STRICT))
    r = glc.run(cfg)
    assert "site_level_bound" not in r
    assert r["reference_screening"]["full_diagonal_clusters"] >= 1
    assert energy(r) == pytest.approx(energy(glc.run(dict(cfg, limits=dict(compact_states=False)))))


def test_signed_corners_keep_excitation_guard():
    cfg = signed_chain(2, 4)
    cfg["model"]["field"] = [0, 0, 0]
    for bond in cfg["model"]["bonds"]:
        bond["J"] = [[.2, 0, 0], [0, .2, 0], [0, 0, bond["J"][2][2]]]
    cfg["expansion"]["excitations"] = True
    with pytest.raises(ValueError, match="nonpositive longitudinal"):
        glc.run(dict(cfg, limits=STRICT))


@pytest.mark.skipif(not glc.has_spglib, reason="symmetry disabled")
@pytest.mark.parametrize("spin", [1.5, 2, 16.5])
def test_signed_spin_space_with_staggered_insertion(spin):
    model = glc.model(glc.unit_cell([1]))
    a, b = model.add_spin(spin), model.add_spin(spin, [.5])
    model.add_exchange(a, b, [0], 1.)
    model.add_exchange(b, a, [1], 1.)
    for site in (a, b):
        model.add_exchange(site, site, [1], .13)
    calc = glc.ising(model, axes=[[1, 0, 0], [-1, 0, 0]], order=4, algorithm="sites")
    calc.add_observable("m", glc.spin("x", weights=[1, -1]))
    cfg = calc.request()
    sym = dict(enabled=True, action="spin_space", antiunitary=True, require_reduction=True)
    r = glc.run(dict(cfg, symmetry=sym))
    check_corners(r)
    assert r["cluster_orbits"] > 0
    assert r["site_level_bound"]["max_indexed_level"] == [2, 2]
    close_measured(r, glc.run(cfg))
    if spin <= 2:
        full = dict(reference_certificate=False, site_level_bound=False)
        close_measured(r, glc.run(dict(cfg, limits=full)))
