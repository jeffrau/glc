"""Joint actions on complete degenerate reference spaces."""
import itertools

import pytest

import glc

np = pytest.importorskip("numpy")


def matrices():
    w = np.array([[1, 1, 1, 1], [1, -1, 1, -1],
                  [1, 1, -1, -1], [1, -1, -1, 1]], dtype=complex)/2
    for order in itertools.permutations(range(3)):
        if order == (0, 1, 2):
            continue
        p = np.eye(3)[:, order]
        d = np.eye(4, dtype=complex)
        d[1:, 1:] = round(np.linalg.det(p))*p
        yield w, d


def cell(*, order=6, reverse=False, gauge="original", error=0., generators=(0, 2),
         probes=True, limits=None, offset=0, storage="auto", method="intertwiner"):
    w = next(matrices())[0]
    u = np.eye(4)
    if gauge == "dyadic":
        u = w
    if gauge == "complex":
        u = np.diag([1, 1j, -1, -1j])
    v = u @ w
    left = np.diag([0, 1, 2, 2, 2, 3, 3, 3, 3])
    right = np.diag([0, 1])

    def unit(n, i, j):
        a = np.zeros((n, n))
        a[i, j] = 1
        return a

    x = unit(9, 0, 1)
    y = unit(9, 0, 2)
    ops = {"x": (x+x.T).tolist(), "y": (y+y.T).tolist()}
    for i, j in itertools.product(range(4), repeat=2):
        a = unit(9, i+5, j+1)
        ops[f"A{i}{j}"], ops[f"B{i}{j}"] = a.tolist(), a.T.tolist()
    t = unit(2, 0, 1)
    ops2 = {"x": (t+t.T).tolist(), "p": t.tolist(), "m": t.T.tolist(),
            "z": unit(2, 0, 0).tolist()}
    m = glc.model()
    if reverse:
        b = m.add_local(right.tolist(), ops2)
    a = m.add_local(left.tolist(), ops)
    if not reverse:
        b = m.add_local(right.tolist(), ops2)
    for i, j in itertools.product(range(4), repeat=2):
        weight = complex(v[i, j]) + (error if i == j == 0 else 0)
        if weight:
            m.add_product(a, f"A{i}{j}", b, "p" if not j else "z", [offset], weight)
            m.add_product(b, "m" if not j else "z", a, f"B{i}{j}", [-offset], weight.conjugate())
    spec = []
    for k in generators:
        d = list(matrices())[k][1]
        action = np.eye(9, dtype=complex)
        action[2:5, 2:5] = d[1:, 1:]
        action[5:, 5:] = v @ d @ v.conj().T
        local = [dict(unitary=action.tolist()), dict(identity=True)]
        spec.append(dict(name=f"g{k}", local=local[::-1] if reverse else local))
    symmetry = dict(method=method, generators=spec) if spec else "off"
    calc = glc.local_product(m, order=order, internal_symmetry=symmetry,
                             limits=limits, wave_storage=storage)
    calc.add_two_particle(momenta=[[0]])
    if probes:
        calc.add_dynamical_structure_factor({
            "pair": glc.product(m.cell.bond(a, b, [offset]), "x", "x"),
            "outside": glc.operator(a, "y")})
    return calc


def check_analytic(r):
    info = r["internal_symmetry"]
    assert info["mode"] == "intertwiner" and info["representation_certificates"]
    assert info["peak_rank_columns"] <= 3
    assert all(value == 0 for value in r.series("energy_per_cell").coefficients)
    for row in r["hopping"]:
        assert row["a"] == row["b"]
        assert [complex(*z) for z in row["coefficients"]] == [1]+[0]*6
    pair, = r["two_particle"]["interaction"]
    assert [complex(*z) for z in pair["coefficients"]] == pytest.approx(
        [0, 0, -1, 0, 1, 0, -2], abs=1e-14, rel=0)
    assert r.series("two_particle_weight_q0_probe0").coefficients == pytest.approx(
        [1, 0, -1, 0, 3, 0, -10], abs=1e-14, rel=0)
    assert r.series("two_particle_weight_q0_probe1").coefficients == pytest.approx(
        [0]*7, abs=1e-14, rel=0)


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("gauge", ["original", "dyadic", "complex"])
def test_joint_s3(reverse, gauge):
    calc = cell(reverse=reverse, gauge=gauge, offset=1 if reverse else 0)
    info = glc.symmetry(calc.request(), internal=True)
    assert info["generators"] == ["g0", "g2"]
    check_analytic(calc.run())


@pytest.mark.parametrize("generators", [(), (0,), (1,), (2,), (3,), (4,), (2, 3)])
def test_one_generator_cannot_clear_the_collision(generators):
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        cell(generators=generators, order=1, probes=False).run()


@pytest.mark.parametrize("amplitude", [2**-20, 2**-50])
@pytest.mark.parametrize("method", ["characters", "intertwiner"])
def test_hidden_second_order_breaking(amplitude, method):
    with pytest.raises(ValueError, match="interaction"):
        cell(error=amplitude, order=1, method=method).run()
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        cell(generators=(), error=amplitude, order=1).run()


def test_no_unchecked_dense_actions():
    cfg = cell().request()
    g = cfg["expansion"]["internal_symmetry"]["generators"][0]
    g["local"][0]["U"][0][0] = 1+2**-50
    with pytest.raises(ValueError, match="exact unitarity"):
        glc.run(cfg)
    with pytest.raises((ValueError, RuntimeError), match="max_support_workspace_bytes"):
        cell(limits=dict(max_support_workspace_bytes=512)).run()
    with pytest.raises(RuntimeError, match="resonance"):
        cell(limits=dict(reference_certificate=False)).run()


def test_duplicate_and_nonunitary_actions():
    with pytest.raises(ValueError, match="unique names"):
        cell(generators=(0, 0)).run()
    bad = cell().request()
    spec = bad["expansion"]["internal_symmetry"]
    spec["method"] = "approximate"
    with pytest.raises(ValueError, match="method"):
        glc.run(bad)


def test_all_single_fixed_vectors_and_joint_exact_rank():
    # For the prescribed 1 -> 3 map the intertwiner equations reduce to
    # fixed vectors. Compute all 3x3 minors independently over integers.
    def minors(rows):
        for a, b, c in itertools.combinations(rows, 3):
            yield int(np.dot(a, np.cross(b, c)))
    stack = []
    for w, d in matrices():
        forbidden = (d[1:, 1:].real - np.eye(3)).astype(int)
        assert not any(minors(forbidden))
        stack.extend(forbidden)
        np.testing.assert_array_equal(w.conj().T @ w, np.eye(4))
    assert any(minors(stack))


@pytest.mark.parametrize("target", ["h0", "v"])
def test_intertwiner_checks_original_onsite(target):
    cfg = cell().request()
    site = cfg["model"]["sites"][0]
    matrix = site.setdefault(target, np.zeros((9, 9)).tolist())
    matrix[0][2] = matrix[2][0] = 2**-80
    with pytest.raises(ValueError, match="block 0"):
        glc.run(cfg)


@pytest.mark.parametrize("method", ["characters", "intertwiner"])
def test_intertwiner_scalar_complex_character(method):
    # Cyclic symmetry alone is sufficient here. The physical basis is
    # complex and the charge of the level at energy 2 is -i.
    from test_internal_symmetry import levels, cyclic
    from test_local_python import compare_local_coefficients
    cfg = levels()
    cfg["expansion"]["internal_symmetry"] = cyclic(1, 3, 2)
    reference = glc.run(cfg)
    u = [[1, 0, 0], [0, -1, 0], [0, 0, [0, -1]]]
    cfg["expansion"]["internal_symmetry"] = dict(method=method, generators=[
        dict(name="q", local=[dict(U=u)])])
    result = glc.run(cfg)
    assert result["internal_symmetry"]["representation_certificates"]
    compare_local_coefficients(reference, result)


def test_connected_resonance_with_shared_irrep():
    cfg = cell(generators=(0,), order=1).request()
    cfg["expansion"]["internal_symmetry"]["generators"][0]["local"][0] = dict(identity=True)
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        glc.run(cfg)


def plaquettes(n=2, *, strength=.75, anisotropy=0., field=0., policy="su2",
               probes=False, storage="dense", limits=None, ordering=(0, 1, 2, 3)):
    m = glc.model()
    a, b, c, d = sites = [m.add_spin(.5, [i/4], field=[0,0,field]) for i in range(4)]
    for i,j in ((a,b),(c,d)):
        m.add_exchange(i,j,[0],1.)
    for i,j in itertools.product([a,b],[c,d]):
        m.add_exchange(i,j,[0],strength)
    m.add_exchange(d,a,[1],[[.5,0,0],[0,.5,0],[0,0,.5+anisotropy]])
    calc = glc.local_product(m,blocks=[[sites[i] for i in ordering]], order=n,
                         internal_symmetry=policy,wave_storage=storage,limits=limits)
    calc.add_two_particle(momenta=[[.125]] if probes else None)
    if probes:
        calc.add_dynamical_structure_factor({"z":glc.spin([0,0,1],weights=[1,0,0,0])})
    return calc

def two_plaquettes(storage, compact, order=4, *, policy="su2", extra_link=False):
    model = glc.model()
    groups = [[model.add_spin(.5, [(4*k+i)/8]) for i in range(4)] for k in range(2)]
    for a, b, c, d in groups:
        model.add_exchange(a, b, [0], 1)
        model.add_exchange(c, d, [0], 1)
        for i, j in itertools.product([a, b], [c, d]):
            model.add_exchange(i, j, [0], .75)
    link = model.cell.bond(groups[0][3], groups[1][0], [0])
    model.add_exchange(link, .5)
    if extra_link:
        # Break both local dimer swaps while keeping the spin invariant.
        model.add_exchange(groups[0][0], groups[1][2], [0], .125)
    calc = glc.local_product(model, blocks=groups, order=order, internal_symmetry=policy,
                             wave_storage=storage, limits=dict(compact_states=compact))
    calc.add_two_particle(momenta=[[0]])
    internal = model.cell.bond(groups[0][0], groups[0][2], [0])
    calc.add_dynamical_structure_factor({
        "scalar": glc.bond_operator(link, np.eye(3).tolist()),
        "internal": glc.bond_operator(internal, np.eye(3).tolist()),
    })
    return calc


def singlet_block():
    # Construct the exact eight-spin Hamiltonian in the M=0 product basis,
    # independently of block frames, then select all copies of spin zero.
    states = [x for x in range(256) if x.bit_count() == 4]
    def exchange(i, j):
        op = np.zeros((len(states), len(states)))
        mask = (1 << i) | (1 << j)
        for a, x in enumerate(states):
            if (x & mask) in (0, mask):
                op[a, a] = .25
            else:
                op[a, a] = -.25
                op[states.index(x ^ mask), a] = .5
        return op
    j2 = 6*np.eye(70)+2*sum(exchange(i, j) for i, j in itertools.combinations(range(8), 2))
    e, u = np.linalg.eigh(j2)
    q = u[:, abs(e) < 1e-11]
    assert q.shape == (70, 14)
    h = np.zeros_like(j2)
    for a in [0, 4]:
        h += exchange(a, a+1)+exchange(a+2, a+3)
        for b, c in itertools.product([0, 1], [2, 3]):
            h += .75*exchange(a+b, a+c)
    return tuple(q.T @ op @ q for op in (h, exchange(3, 4), exchange(0, 6), exchange(0, 2)))


@pytest.mark.parametrize("storage,compact", [("dense", False), ("dense", True), ("sparse", True)])
@pytest.mark.parametrize("policy,extra_link", [("su2", False), (None, True)])
def test_physical_singlets_with_ed(storage, compact, policy, extra_link):
    ed = pytest.importorskip("glc_ed.contour")
    h, x, y, z = singlet_block()
    physical = h + .5*x + (.125*y if extra_link else 0)
    r = two_plaquettes(storage, compact, policy=policy, extra_link=extra_link).run()
    assert r["internal_symmetry"]["su2_certificates"] > 0
    if policy is None:
        from test_local_python import compare_local_coefficients
        forced = two_plaquettes(storage, compact, policy="su2", extra_link=True).run()
        compare_local_coefficients(r, forced)
    diag = sum(np.array([complex(*z) for z in row["coefficients"]])
               for row in r["hopping"] if row["a"] == row["b"])
    pair, = r["two_particle"]["interaction"]
    pair_gap = diag+np.array([complex(*z) for z in pair["coefficients"]])
    assert r["physical_spins_per_cell"] == 8
    # Ensure the comparison includes finite intensities in both sectors.
    assert r.series("one_particle_weight_q0_probe1").coefficients[0] == pytest.approx(3/128)
    if extra_link:
        assert r.series("two_particle_weight_q0_probe0").coefficients[2] > 1e-5
    for band, gap, channel in [(ed.level(1, 2), diag/2, "one"), (ed.level(3), pair_gap, "two")]:
        result = ed.series(h, physical, 4, excited=band, operators={"x": x, "z": z}).require()
        np.testing.assert_allclose(result["energy"], r.series("energy_per_cell").coefficients, atol=1e-10, rtol=0)
        np.testing.assert_allclose(result["gap"], gap, atol=1e-10, rtol=0)
        for probe, key in enumerate(("x", "z")):
            name = f"{channel}_particle_weight_q0_probe{probe}"
            # ED uses the entire cell. Both GLC channels are per physical spin.
            np.testing.assert_allclose(result["weight", key, key]/8,
                                       r.series(name).coefficients, atol=1e-10, rtol=0)


@pytest.mark.parametrize("storage", ["dense", "sparse", "auto"])
@pytest.mark.parametrize("gauge", ["original", "dyadic", "complex"])
def test_complete_packet_at_each_cut(storage, gauge):
    from test_local_python import compare_local_coefficients
    ref = cell(gauge=gauge, limits=dict(compact_states=False)).run()
    r = cell(gauge=gauge, storage=storage).run()
    assert ref["internal_symmetry"]["compact_representation_solves"] == 0
    assert r["internal_symmetry"]["compact_representation_solves"]
    assert r["largest_cluster_states"] < ref["largest_cluster_states"]
    check_analytic(r)
    compare_local_coefficients(ref, r)


@pytest.mark.parametrize("storage", ["dense", "sparse", "auto"])
@pytest.mark.parametrize("probes", [False, True])
def test_singlet_plaquette_chain(storage, probes):
    from test_local_python import compare_local_coefficients
    ref = plaquettes(probes=probes, limits=dict(compact_states=False)).run()
    r = plaquettes(probes=probes, storage=storage).run(threads=2 if glc.has_openmp else 1)
    assert r["internal_symmetry"]["compact_representation_solves"] == 2
    assert r["largest_cluster_states"] < 500
    assert ref["largest_cluster_states"] == 4096
    compare_local_coefficients(ref, r)


@pytest.mark.parametrize("policy", [None, "auto"])
@pytest.mark.parametrize("storage,compact", [("dense", False), ("dense", True),
                                             ("sparse", True), ("auto", True)])
def test_automatic_spin_when_magnetization_is_insufficient(policy, storage, compact):
    from test_local_python import compare_local_coefficients
    opts = dict(storage=storage, probes=True, limits=dict(compact_states=compact))
    calc = plaquettes(policy=policy, **opts)
    if policy is None:
        assert "internal_symmetry" not in calc.request()["expansion"]
    inspection = glc.symmetry(calc.request(), internal=True)
    assert inspection["mode"] == "auto"
    assert inspection["verification"] == "scalar_spin_products"
    assert [g["name"] for g in inspection["generators"]] == ["level_number"]
    r = calc.run(threads=2 if glc.has_openmp else 1)
    info = r["internal_symmetry"]
    assert info["packet_twice_spin"] == inspection["packet_twice_spin"]
    assert info["charge_certificates"] == 0
    assert info["su2_certificates"] == info["representation_certificates"] == 2
    assert info["compact_representation_solves"] == (2 if compact else 0)
    forced = plaquettes(policy="su2", **opts).run()
    assert forced["internal_symmetry"]["mode"] == "su2"
    assert forced["internal_symmetry"]["su2_certificates"] == 2
    compare_local_coefficients(forced, r)


@pytest.mark.parametrize("policy", [
    "off", dict(generators=[dict(name="magnetization",
                                 local=[dict(charges=[i.bit_count() for i in range(16)])])])
])
def test_no_implicit_spin_with_explicit_controls(policy):
    calc = plaquettes(policy=policy)
    assert "packet_twice_spin" not in glc.symmetry(calc.request(), internal=True)
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        calc.run()


@pytest.mark.parametrize("strength,shorter", [(.7, "energy_sum"), (.8, "interval")])
def test_three_policies_agree_without_resonance(strength, shorter):
    from test_local_python import compare_local_coefficients
    results = [plaquettes(n=3, probes=True, strength=strength, policy=p,
                          storage="auto").run() for p in (None, "su2", "off")]
    for r in results:
        info = r["internal_symmetry"]
        assert info[shorter+"_certificates"] > 0
        assert info.get("su2_certificates", 0) == 0
        compare_local_coefficients(results[-1], r)
    if shorter == "interval":
        assert results[0]["internal_symmetry"]["status"] == "unneeded"


def test_cyclic_charge_precedes_spin():
    from test_internal_symmetry import grouped
    info = grouped().run()["internal_symmetry"]
    assert info["mode"] == "auto"
    assert info["verification"] == "scalar_spin_products"
    assert info["charge_certificates"] == 2
    assert info["su2_certificates"] == info["representation_comparisons"] == 0
    # The triplet pair can have total spin zero. The cycle is essential.
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        grouped(internal_symmetry="su2").run()


def test_automatic_spin_declines_without_changing_other_checks():
    from test_local_python import compare_local_coefficients
    opts = dict(strength=.7, anisotropy=.125, probes=True)
    auto = plaquettes(policy=None, **opts).run()
    info = auto["internal_symmetry"]
    assert "packet_twice_spin" not in info
    assert info["generators"][0]["name"] == "level_number"
    assert any("anisotropic interaction" in k for k in info["rejected"])
    compare_local_coefficients(auto, plaquettes(policy="off", **opts).run())
    with pytest.raises(ValueError, match="anisotropic interaction"):
        plaquettes(policy="su2", **opts).run()


def test_optional_spin_budget():
    opts = dict(limits=dict(max_support_workspace_bytes=65536))
    report = glc.symmetry(plaquettes(policy=None, **opts).request(), internal=True)
    assert "packet_twice_spin" not in report
    assert report["generators"][0]["name"] == "level_number"
    assert any("max_support_workspace_bytes" in k for k in report["rejected"])
    with pytest.raises((ValueError, RuntimeError), match="max_support_workspace_bytes"):
        glc.symmetry(plaquettes(policy="su2", **opts).request(), internal=True)


@pytest.mark.parametrize("key", ["selection_rules", "reference_certificate"])
def test_disable_spin_proof(key):
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        plaquettes(policy=None, limits={key: False}).run()


@pytest.mark.parametrize("perturbation", ["field", "interblock", "strong", "weak"])
def test_spin_proof_needs_physical_isotropy(perturbation):
    cfg = plaquettes(field=2**-50 if perturbation == "field" else 0.,
                     anisotropy=2**-50 if perturbation == "interblock" else 0.).request()
    block = cfg["model"]["sites"][0]
    if perturbation == "strong":
        block["internal_bonds"][1]["J"][1][1] += 2**-50
    elif perturbation == "weak":
        block["weak_bonds"].append(dict(a=0, b=1, J=np.diag([1., 1., 1.+2**-50]).tolist()))
    with pytest.raises(ValueError, match="su2"):
        glc.run(cfg)
    del cfg["expansion"]["internal_symmetry"]
    assert "packet_twice_spin" not in glc.symmetry(cfg, internal=True)
    if perturbation in ("field", "interblock"):
        with pytest.raises(RuntimeError, match="resonance in sector 2"):
            glc.run(cfg)


@pytest.mark.parametrize("policy", [None, "su2", "off"])
def test_su2_rejects_a_common_total_spin(policy):
    # At the perimeter ring point, the J=0 channel of the lowest pair
    # overlaps a single-ring singlet and a single leg breaks the cycle.
    c = plaquettes(n=1, strength=1., policy=policy)
    cfg = c.request()
    cfg["model"]["sites"][0]["internal_bonds"] = [
        dict(a=i, b=(i+1) % 4, J=1.) for i in range(4)]
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        glc.run(cfg)


def test_resource_limits_never_allow_unchecked_results():
    for key in ["max_states", "max_local_workspace_bytes", "max_support_workspace_bytes"]:
        with pytest.raises((ValueError, RuntimeError), match=key):
            plaquettes(limits={key: 1}).run()
    with pytest.raises(ValueError, match="sparse"):
        cell(storage="sparse", limits=dict(compact_states=False)).run()
    with pytest.raises(ValueError, match="selection_rules"):
        plaquettes(limits=dict(selection_rules=False)).run()


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("gauge", ["original", "dyadic", "complex"])
def test_closed_group_crosscheck(storage, gauge):
    from test_local_python import compare_local_coefficients
    c = cell(gauge=gauge, storage=storage, method="characters")
    report = glc.symmetry(c.request(), internal=True)
    assert report["mode"] == "characters"
    assert report["group_order"] == 6
    r = c.run()
    assert r["internal_symmetry"]["compact_representation_solves"]
    assert r["internal_symmetry"]["peak_rank_columns"] == 0
    compare_local_coefficients(cell(gauge=gauge).run(), r)


@pytest.mark.parametrize("generators", [(0,), (2,), (2, 3)])
def test_character_overlap_in_proper_subgroup(generators):
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        cell(method="characters", generators=generators, order=1).run()


def multiplets(n, k, method, storage="auto", *, parity=True):
    # One cyclic permutation and a reflection act on both bands. Add a
    # central involution on the upper band. The two-particle representation
    # has n**2 copies of the trivial central character, the upper band none.
    m = glc.model()
    d = n+k+1
    h = np.diag([0]+[1]*n+[2]*k)
    x = np.zeros((d, d))
    x[1:n+1, 0] = x[0, 1:n+1] = 1
    a = m.add_local(h.tolist(), {"x": x.tolist()})
    m.add_product(a, "x", a, "x", [1], .25)
    low, high = list(range(1, n+1)), list(range(n+1, d))
    ops = [dict(permutation=[0]+low[1:]+low[:1]+high[1:]+high[:1]),
           dict(permutation=[0]+low[::-1]+high[::-1])]
    if parity:
        ops.append(dict(unitary=np.diag([1]*(n+1)+[-1]*k).tolist()))
    generators = [dict(name=f"g{i}", local=[op]) for i, op in enumerate(ops)]
    c = glc.local_product(m, order=1, wave_storage=storage,
                          internal_symmetry=dict(method=method, generators=generators))
    c.add_two_particle()
    return c


@pytest.mark.parametrize("n,k,size", [(2, 3, 12), (8, 6, 384)])
def test_large_character_products(n, k, size):
    from test_local_python import compare_local_coefficients
    direct = multiplets(n, k, "intertwiner").run()
    chars = multiplets(n, k, "characters", "sparse").run()
    rank, info = direct["internal_symmetry"], chars["internal_symmetry"]
    assert info["group_order"] == (24 if n == 2 else 96)
    assert info["representation_certificates"] > 0
    if size > 256:
        assert rank["representation_limit_fallbacks"] > 0
        assert rank["representation_certificates"] == 0
        assert chars["largest_cluster_states"] < direct["largest_cluster_states"]
    else:
        assert rank["peak_rank_columns"] == size
        assert rank["representation_certificates"] == info["representation_certificates"]
    compare_local_coefficients(direct, chars)


@pytest.mark.parametrize("method", ["intertwiner", "characters"])
def test_overlapping_multiplets_fall_back(method):
    # The overlap is real, but the upper band is disconnected. The
    # exhaustive connectivity test, alone, must decide this example.
    r = multiplets(2, 3, method, parity=False).run()
    assert r["internal_symmetry"]["representation_certificates"] == 0
    assert r["internal_symmetry"]["full_solves"]


def test_character_closure_is_bounded():
    m = glc.model()
    m.add_local(np.diag([0]+[1]*23).tolist(), {})
    mapping = [0]
    for n in [5, 7, 11]:
        i = len(mapping)
        mapping.extend([*range(i+1, i+n), i])
    gen = dict(name="p", local=[dict(permutation=mapping)])
    calc = glc.local_product(m, order=1,
                             internal_symmetry=dict(method="characters", generators=[gen]))
    with pytest.raises((ValueError, RuntimeError), match="128 elements|work limit"):
        glc.symmetry(calc.request(), internal=True)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_closed_support_with_tuple_index(storage):
    from test_local_python import compare_local_coefficients
    # 16^4 > 32*800. The direct lookup table no longer fits, while
    # the complete support (including free multiplet steps) still does.
    req = dict(max_states=800, local_graphs=False, kernel_cache_bytes=0)
    compact = plaquettes(3, storage=storage, limits=req).run()
    assert compact["largest_cluster_states"] == 686
    compare_local_coefficients(plaquettes(3, storage="auto").run(), compact)


@pytest.mark.parametrize("method", ["intertwiner", "characters", "su2", "auto"])
def test_representation_cli_replay(tmp_path, method):
    import json
    import os
    import subprocess
    binary = os.environ.get("GLC_TEST_BINARY")
    if not binary:
        pytest.skip("Set GLC_TEST_BINARY to exercise the CLI")
    c = (two_plaquettes("sparse", True, policy=method, extra_link=True) if method in ("su2", "auto")
         else cell(method=method, gauge="complex"))
    path = tmp_path / "request.json"
    path.write_text(json.dumps(glc.native_input(c.request())))
    info = json.loads(subprocess.check_output([binary, "symmetry", str(path), "--internal"]))
    assert info == glc.symmetry(c.request(), internal=True)
    actual = json.loads(subprocess.check_output([binary, "run", str(path)]))
    expected = c.run()
    for name in ("internal_symmetry", "hopping", "two_particle", "series"):
        assert actual[name] == expected[name]
    assert actual["internal_symmetry"]["peak_forbidden_rhs"] < 1e-15
