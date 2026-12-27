"""Physical and symmetry-adapted inputs for the same four-spin tube."""
import itertools

import pytest

import glc


def grouped(*, breaking=0, twist=.25, permutation=(0, 1, 2, 3), order=2, **options):
    cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1], dimension=1)
    sites = [cell.add_site([0, y, z]) for y, z in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    model = glc.model(cell, spin=.5)
    for i, a in enumerate(sites):
        b = sites[(i + 1) % 4]
        model.add_exchange(a, b, [0], 1)
        model.add_exchange(a, a, [1], 1 + (breaking if i == 0 else 0))
        model.add_exchange(a, b, [1], twist)
    calc = glc.local_product(model, blocks=[[sites[i] for i in permutation]],
                             order=order, **options)
    calc.add_two_particle()
    return calc


def ring_basis():
    """Resolve the orbit of each physical bit string without using GLC frames."""
    np = pytest.importorskip("numpy")
    shift = [(2*x % 16) | (x >> 3) for x in range(16)]
    plus = np.zeros((4, 16, 16))
    for i, x in itertools.product(range(4), range(16)):
        if (x >> i) & 1:
            plus[i, x ^ (1 << i), x] = 1
    spins = {"p": plus, "m": plus.transpose(0, 2, 1),
             "z": plus @ plus.transpose(0, 2, 1) - .5*np.eye(16)}
    factors = [("p", "m", .5), ("m", "p", .5), ("z", "z", 1.)]
    h = sum(c*spins[l][i] @ spins[r][(i+1) % 4] for i in range(4) for l, r, c in factors)
    blocks = {}
    for x in range(16):
        orbit = [x]
        while shift[orbit[-1]] != x:
            orbit.append(shift[orbit[-1]])
        if x != min(orbit):
            continue
        for k in range(4):
            if k*len(orbit) % 4:
                continue
            v = np.zeros(16, complex)
            v[orbit] = [(-1j)**(k*i)/np.sqrt(len(orbit)) for i in range(len(orbit))]
            blocks.setdefault((2-x.bit_count(), k), []).append(v)
    levels = []
    for (m, k), vectors in blocks.items():
        b = np.array(vectors).T
        e, u = np.linalg.eigh(b.conj().T @ h @ b)
        levels.extend((round(en), k, m, v) for en, v in zip(e, (b @ u).T))
    levels.sort(key=lambda row: row[:3])
    e, k, m, u = map(np.asarray, zip(*levels))
    u = u.T
    np.testing.assert_allclose(u.conj().T @ u, np.eye(16), atol=1e-14)
    np.testing.assert_allclose(u.conj().T @ h @ u, np.diag(e), atol=1e-14)
    np.testing.assert_allclose(np.eye(16)[:, shift] @ u, u*(1j**k), atol=1e-14)
    assert list(k[:4]) == [0, 2, 2, 2] and set(k[e == 0]) == {1, 2, 3}
    return spins, factors, e, k, m, u


def adapted(*, breaking=0, twist=.25, order=2, **options):
    np = pytest.importorskip("numpy")
    spins, factors, e, k, m, u = ring_basis()
    ops = {}
    for axis, dm in [("p", 1), ("z", 0)]:
        for q in range(4):
            bare = sum((-1j)**(i*q)*spins[axis][i] for i in range(4))/2
            a = u.conj().T @ bare @ u
            allowed = ((k[:, None]-k[None, :]-q) % 4 == 0) & (m[:, None]-m[None, :] == dm)
            assert np.max(abs(a[~allowed])) < 1e-14
            a = np.where(allowed, a, 0)
            if axis == "p":
                ops["p"+str(q)] = a
                ops["m"+str(-q % 4)] = a.conj().T
            elif q in (0, 2):
                ops["z"+str(q)] = (a + a.conj().T)/2
            elif q == 1:
                ops["z1"], ops["z3"] = a, a.conj().T
    for x in spins:
        ops[x] = sum(ops[x+str(q)] for q in range(4))/2
    terms = [(l+str(q), r+str(-q % 4), c*(1+twist*(-1j)**q))
             for l, r, c in factors for q in range(4)]
    if breaking:
        terms.extend((l, r, breaking*c) for l, r, c in factors)
    v = sum(c*np.kron(ops[l], ops[r]) for l, r, c in terms)
    orig = sum(c*np.kron(spins[l][i], spins[r][i]*(1+breaking*(i == 0)) +
                         twist*spins[r][(i+1) % 4]) for i in range(4) for l, r, c in factors)
    uu = np.kron(u, u)
    np.testing.assert_allclose(v, uu.conj().T @ orig @ uu, atol=2e-14, rtol=0)
    pair = np.flatnonzero((e[:, None] == -1) & (e[None, :] == -1))
    outside = np.flatnonzero(((e[:, None] == 0) & (e[None, :] == -2)) |
                             ((e[:, None] == -2) & (e[None, :] == 0)))
    assert bool(np.max(abs(v[np.ix_(pair, outside)]))) == bool(breaking)
    model = glc.model()
    a = model.add_local(np.diag(e).tolist(), {x: o.tolist() for x, o in ops.items()},
                        physical_spins=4)
    for l, r, c in terms:
        model.add_product(a, l, a, r, [1], c)
    options.setdefault("internal_symmetry", "off")
    calc = glc.local_product(model, order=order, **options)
    calc.add_two_particle()
    return calc, u


def test_grouped_unresolved_control():
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        grouped(internal_symmetry="off").run()


def test_adapted_reference_and_broken_link():
    r = adapted()[0].run()
    assert r.series("energy_per_site").coefficients == pytest.approx(
        [-.5, 0, -161/1536], abs=2e-14, rel=0)
    assert r["largest_cluster_states"] == 4096
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        adapted(breaking=2**-10)[0].run()


def cycle():
    return dict(name="cycle", local=[dict(constituent_map=[1, 2, 3, 0])])


def explicit(*generators):
    return dict(generators=list(generators))


def rotation(result):
    import numpy as np
    v = np.array(result["local_frames"][0]["rotation"])
    return v[:, :, 0]+1j*v[:, :, 1]


def compare_ring(r, independent, *, tol=3e-13):
    """Compare all hopping and pair matrix elements in a common triplet frame."""
    np = pytest.importorskip("numpy")
    a, u = independent
    ref = a.run()
    u = u @ rotation(ref)
    v = rotation(r)
    basis = u[:, 1:4].conj().T @ v[:, 1:4]
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(3), atol=tol, rtol=0)
    assert r.series("energy_per_site").coefficients == pytest.approx(
        ref.series("energy_per_site").coefficients, abs=tol, rel=0)

    def coefficients(result, pair):
        def unpack(k):
            t = result["two_particle"]["pair_types"][k]
            return t["relative"][0], t["a"]*3+t["b"]
        size = 9 if pair else 3
        rows = result["two_particle"]["interaction"] if pair else result["hopping"]
        grouped = {}
        for row in rows:
            if pair:
                x, i = unpack(row["row"])
                y, j = unpack(row["column"])
                key = x, y, tuple(row["displacement"])
            else:
                key = tuple(row["delta"])
                i, j = row["a"], row["b"]
            block = grouped.setdefault(key, np.zeros(
                (result["computed_order"]+1, size, size), dtype=complex))
            block[:, i, j] = [complex(*z) for z in row["coefficients"]]
        return grouped

    for pair, q in [(False, basis), (True, np.kron(basis, basis))]:
        trial, control = coefficients(r, pair), coefficients(ref, pair)
        zeros = np.zeros((r["computed_order"]+1, *q.shape))
        for k in trial.keys() | control.keys():
            np.testing.assert_allclose(trial.get(k, zeros),
                                       q.conj().T @ control.get(k, zeros) @ q,
                                       atol=tol, rtol=0, err_msg=str(k))


def test_explicit_grouped_full():
    calc = grouped(internal_symmetry=explicit(cycle()), symmetry=False,
                   limits=dict(compact_states=False))
    report = glc.symmetry(calc.request(), internal=True)
    r = calc.run()
    assert r["full_solves"] == 2
    assert report["generators"] == r["internal_symmetry"]["generators"]
    assert report["generators"][0]["modulus"] == 4
    f = r["local_frames"][0]
    q = f["internal_charges"]["cycle"]
    assert q[:4] == [0, 2, 2, 2]
    assert sorted(q[4:11]) == [1]*3+[2]+[3]*3
    assert f["total_spin"][:4] == [0, 1, 1, 1]
    assert sorted(f["magnetic_number"][1:4]) == [-1, 0, 1]
    compare_ring(r, adapted())


def test_tiny_symmetry_breaking_is_fatal():
    calc = grouped(internal_symmetry=explicit(cycle()), breaking=2**-48)
    with pytest.raises(ValueError, match="cycle.*interaction"):
        glc.symmetry(calc.request(), internal=True)
    with pytest.raises(ValueError, match="cycle.*interaction"):
        calc.run()


@pytest.mark.parametrize("bad", [
    dict(constituent_map=[1, 2, 3, 1]),
    dict(constituent_map=[1, 0, 2, 3]),
    dict(constituent_map=[1, 2, 3, 0], identity=True),
    dict(identitiy=True), dict(identity=False), dict(charges=[0, 1]),
    dict(charges=[0, 1, True]), dict(permutation=[]), dict(unitary=[[1., 0], [0, 1]])
])
def test_bad_actions(bad):
    with pytest.raises(ValueError):
        grouped(internal_symmetry=explicit(dict(name="bad", local=[bad]))).run()


def test_bad_options():
    for spec in (False, "unknown", {}, explicit(), explicit(cycle(), cycle()),
                 explicit(dict(name="short", local=[])),
                 explicit(dict(cycle(), modulus=4)), explicit(dict(cycle(), misprint=1))):
        with pytest.raises(ValueError):
            grouped(internal_symmetry=spec).run()
    with pytest.raises(ValueError, match="selection_rules"):
        grouped(internal_symmetry=explicit(cycle()), limits=dict(selection_rules=False)).run()
    with pytest.raises(ValueError, match="nonempty|generators|internal_symmetry"):
        grouped(internal_symmetry={"generators": 3})
    with pytest.raises(ValueError, match="internal_symmetry"):
        glc.experimental.coupled(grouped(internal_symmetry=explicit(cycle())))


def levels(*, d=3, energy=2, coupling=None, order=4):
    from test_local_python import multilevel_chain
    cfg = multilevel_chain(energy, d)
    model = cfg['model']
    cfg["expansion"]["order"] = order
    if coupling is None:
        ops = model["sites"][0]["operators"]
        for name, i, j in [("p", 1, 2), ("m", 2, 1)]:
            ops[name] = [[0]*d for _ in range(d)]
            ops[name][i][j] = 1
        term = model["products"][0]
        term.update(left="p", right="m", coefficient=[0,.17])
        model["products"].append(dict(term, left="m", right="p", coefficient=[0,-.17]))
    else:
        model['products'][0]['coefficient'] = coupling
    # Both probes change charge. The second has a diagonal part too.
    y = model["sites"][0]["operators"]["y"]
    if coupling is None:
        y[0][1], y[1][0], y[1][1] = [0, .5], [0, -.5], .125
    return cfg


def cyclic(*q):
    return explicit(dict(name="phase", modulus=4, local=[dict(charges=list(q))]))


@pytest.mark.parametrize("d, mode, split, reuse", [
    (3, "dense", True, True), (3, "dense", False, False),
    (3, "sparse", True, False), (16, "auto", True, False),
    (16, "sparse", True, True), (16, "dense", True, True),
])
def test_charge_compact_with_noninvariant_probes(d, mode, split, reuse):
    from test_local_python import compare_local_coefficients
    cfg = levels()
    cfg["limits"].update(compact_states=False, split_components=False)
    cfg["expansion"]["internal_symmetry"] = "off"
    ref = glc.run(cfg)
    cfg = levels(d=d)
    cfg["limits"].update(local_graphs=reuse, reuse_response=reuse, split_components=split)
    if not reuse:
        cfg["limits"]["kernel_cache_bytes"] = 0
    cfg["expansion"]["internal_symmetry"] = cyclic(1, -1, 2, *([0]*(d-3)))
    r = glc.run(cfg, wave_storage=mode, threads=2 if reuse and glc.has_openmp else 1)
    report = r["internal_symmetry"]
    assert report["charge_certificates"] and report["peak_charge_entries"]
    assert not report["full_solves"] and not report["charge_limit_fallbacks"]
    assert report["generators"][0]["charges"][0][:3] == [1, 3, 2]
    assert r["largest_cluster_states"] < ref["largest_cluster_states"]
    assert r["dynamics"]["probes"][1]["transition_amplitudes"]
    assert r["two_particle"]["probes"][1]["transition_amplitudes"]
    compare_local_coefficients(ref, r)


@pytest.mark.parametrize("gap", [2., 2.+2**-44])
@pytest.mark.parametrize("amplitude", [.17, 2**-50])
def test_real_resonance_with_a_conserved_charge(gap, amplitude):
    cfg = levels(energy=gap, coupling=amplitude)
    cfg["expansion"]["internal_symmetry"] = cyclic(1, 3, 1)
    # Even and odd separate, but 11 and 02 are BOTH even.
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        glc.run(cfg)
    cfg["expansion"]["internal_symmetry"] = cyclic(1, 3, 2)
    with pytest.raises(ValueError, match="phase.*interaction"):
        glc.run(cfg)


def test_insufficient_charge_and_forced_fallback():
    from test_local_python import compare_local_coefficients
    cfg = levels()
    cfg["expansion"]["internal_symmetry"] = cyclic(1, 3, 1)
    r = glc.run(cfg)
    assert r["internal_symmetry"]["full_solves"] > 0
    with pytest.raises((ValueError, RuntimeError), match="sparse"):
        glc.run(cfg, wave_storage="sparse")
    cfg["expansion"]["internal_symmetry"] = cyclic(1, 3, 2)
    for option in ("reference_certificate", "compact_states"):
        other = glc.run(dict(cfg, limits={option: False}))
        assert other["internal_symmetry"]["charge_certificates"] == 0
        compare_local_coefficients(r, other)


def test_fourth_order_tube():
    _, _, _, k, m, _ = ring_basis()
    charges = explicit(dict(name="k", modulus=4, local=[dict(charges=k.tolist())]),
                       dict(name="m", local=[dict(charges=m.tolist())]))
    r = grouped(order=4, internal_symmetry=explicit(cycle()), wave_storage="sparse").run()
    assert r["internal_symmetry"]["charge_certificates"] == 4
    assert r["largest_cluster_states"] < 30000
    compare_ring(r, adapted(order=4, internal_symmetry=charges))


@pytest.mark.parametrize("ordering", [(0, 1, 2, 3), (0, 2, 1, 3), (3, 2, 0, 1)])
def test_auto_order_and_spatial_independence(ordering):
    np = pytest.importorskip("numpy")
    calc = grouped(permutation=ordering, internal_symmetry="auto", symmetry=glc.has_spglib)
    report = glc.symmetry(calc.request(), internal=True)
    r = calc.run()
    assert r["internal_symmetry"]["generators"] == report["generators"]
    assert sorted(g["modulus"] for g in report["generators"]) == [0, 4]
    assert r["internal_symmetry"]["charge_certificates"] == 2
    a, u = adapted()
    # The native block indices track the requested constituent order.
    p = [sum(((x >> i) & 1) << k for i, k in enumerate(ordering)) for x in range(16)]
    compare_ring(r, (a, u[np.array(p)]))


def test_simultaneous_action_on_reordered_blocks():
    order = (2, 0, 1, 3)
    cfg = grouped(internal_symmetry="auto").request()
    m = cfg["model"]
    other = grouped(permutation=order).request()["model"]["sites"][0]
    m["sites"].append(other)
    for j, bond in enumerate(m["bonds"]):
        bond.update(b=1, right_spin=order.index(bond["right_spin"]), delta=[0])
        if j % 2:
            bond.update(a=1, b=0, left_spin=bond["right_spin"], right_spin=bond["left_spin"])
    symmetry = glc.symmetry(cfg, internal=True)
    g, = [g for g in symmetry["generators"] if g["modulus"] == 4]
    first, second = [a["constituent_map"] for a in g["local"]]
    assert first != second and [order[k] for k in second] == [first[k] for k in order]
    assert glc.run(cfg)["internal_symmetry"]["charge_certificates"]
    cfg["expansion"]["internal_symmetry"] = explicit(
        dict(name="partial", local=[g["local"][0], dict(identity=True)]))
    with pytest.raises(ValueError, match="partial.*interaction"):
        glc.run(cfg)


def test_automatic_does_not_waive_resonance():
    calc = grouped(internal_symmetry="auto", breaking=2**-48)
    info = glc.symmetry(calc.request(), internal=True)
    assert all(g["modulus"] != 4 for g in info["generators"])
    assert any("interaction" in s for s in info["rejected"])
    with pytest.raises(RuntimeError, match="resonance in sector 2"):
        calc.run()
    cfg = grouped(internal_symmetry="auto", limits=dict(selection_rules=False)).request()
    assert not glc.symmetry(cfg, internal=True)["generators"]


@pytest.mark.parametrize("marked", range(4))
def test_mixed_onsite_pair_search(marked):
    # Only the reflection fixing the marked spin survives. Search tries
    # both orders of the empty and populated onsite matrices.
    from test_local_python import compare_local_coefficients
    cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1], dimension=1)
    sites = [cell.add_site([0, y, z]) for y, z in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    term = [[.05, 0], [0, -.05]]
    model = glc.model(cell, sites={a: glc.spin_site(.5, onsite=term) if i == marked
                                   else glc.spin_site(.5) for i, a in enumerate(sites)})
    for i, a in enumerate(sites):
        model.add_exchange(a, sites[(i+1) % 4], [0], 1)
        model.add_exchange(a, a, [1], .2)
    calc = glc.local_product(model, blocks=[sites], order=2)
    calc.add_two_particle()
    result = calc.run(threads=1)
    actions = result["internal_symmetry"]["generators"]
    maps = [g["local"][0]["constituent_map"] for g in actions
            if "constituent_map" in g["local"][0]]
    assert maps == [[(2*marked-i) % 4 for i in range(4)]]
    cfg = calc.request()
    cfg["expansion"]["internal_symmetry"] = "off"
    compare_local_coefficients(result, glc.run(cfg, threads=1))


@pytest.mark.parametrize("kind", ["strong", "weak", "onsite", "onsite_same_size"])
def test_local_proof_uses_both_sides_of_split(kind):
    cfg = grouped(internal_symmetry=explicit(cycle())).request()
    block = cfg["model"]["sites"][0]
    if kind == "strong":
        block["internal_bonds"][0]["J"][0][0] += 2**-48
    elif kind == "weak":
        block["weak_bonds"].append(dict(a=2, b=0, J=2**-48))
    else:
        if kind == "onsite_same_size":
            for spin in block["spins"]:
                spin["onsite"] = [[0, 0], [0, 0]]
        block["spins"][1]["onsite"] = [[0, 0], [0, 2**-75]]
    with pytest.raises(ValueError, match="cycle.*block"):
        glc.run(cfg)


def test_noncommuting_actions_on_a_degenerate_matrix_site():
    model = glc.model()
    h = [[int(i == j and i > 0) for i in range(4)] for j in range(4)]
    model.add_local(h, {})
    p = dict(name="p", local=[dict(permutation=[0, 2, 1, 3])])
    r = dict(name="r", local=[dict(permutation=[0, 1, 3, 2])])
    with pytest.raises(ValueError, match="commuting"):
        glc.local_product(model, order=1, internal_symmetry=explicit(p, r)).run()


def test_unitary_charges_and_dependent_generators():
    np = pytest.importorskip("numpy")
    m = glc.model()
    h = np.diag([0, 1, 2]).tolist()
    a = m.add_local(h, {"x": [[0, 1, 0], [1, 0, 0], [0, 0, 0]]})
    m.add_product(a, "x", a, "x", [1], .25)
    phase = dict(unitary=np.diag([1, -1, 1j]).tolist())
    spec = explicit(dict(name="Q", local=[phase]))
    c = glc.local_product(m, order=2, internal_symmetry=spec)
    c.add_two_particle()
    assert c.run()["internal_symmetry"]["generators"][0]["charges"] == [[0, 2, 1]]
    assert "unitary" in phase and "U" not in phase
    two = dict(name="half", local=[dict(constituent_map=[2, 3, 0, 1])])
    r = grouped(internal_symmetry=explicit(two, cycle())).run()
    labels = r["local_frames"][0]["internal_charges"]
    assert labels["half"] == [k % 2 for k in labels["cycle"]]
    compare_ring(r, adapted())


def ed_cell(seed, mode, rotate=False):
    # Two inequivalent three-level blocks in an isolated translation cell.
    # A physical odd operator connects the vacuum to BOTH excited levels.
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(seed)
    model = glc.Model()
    h = np.diag([0., 1., 2.])
    ops, weak, sites = [], [], []
    def sample():
        return (int(rng.integers(1, 6))+1j*int(rng.integers(-4, 5)))/16
    for i in range(2):
        x = np.zeros((3, 3), complex)
        x[0, 1], x[0, 2] = sample(), sample()
        x = x+x.conj().T
        v = np.zeros_like(x)
        v[1, 2] = sample()
        v = v+v.conj().T
        if rotate:
            # Add an inert even level and rotate into an exact permutation basis.
            u = np.array([[1, 1, 1, 1], [1, -1, -1, 1],
                          [1, 1, -1, -1], [1, -1, 1, -1]])/2
            z = u[:, :3]
            ham = u @ np.diag([0, 1, 2, 5]) @ u.T
            xx, vv = z @ x @ z.T, z @ v @ z.T
        else:
            ham, xx, vv = h, x, v
        sites.append(model.add_local(ham.tolist(), {"x": xx.tolist()}, v=vv.tolist()))
        ops.append(x)
        weak.append(v)
    model.add_product(sites[1], "x", sites[0], "x", [0], .5)
    q = dict(components=[dict(a=0, left="x")])
    p = dict(components=[dict(a=0, left="x", b=1, right="x", delta=[0])])
    cfg = model.request(order=4, two_particle=True, probes=[q, p], momenta=[[0]])
    cfg["expansion"]["internal_symmetry"] = explicit(
        dict(name="odd", modulus=2, local=[dict(charges=[0, 1, 1])]*2))
    if rotate:
        cfg["expansion"]["internal_symmetry"] = explicit(
            dict(name="swap", local=[dict(permutation=[1, 0, 3, 2])]*2))
    r = glc.run(cfg, wave_storage=mode)
    eye = np.eye(3)
    h0 = np.kron(h, eye)+np.kron(eye, h)
    xy = np.kron(*ops)
    physical = h0+np.kron(weak[0], eye)+np.kron(eye, weak[1])+.5*xy
    return r, h0, physical, {"x": np.kron(ops[0], eye), "xy": xy}


@pytest.mark.parametrize("seed, mode", [(1, "sparse"), (72, "dense"), (182, "auto")])
@pytest.mark.parametrize("rotate", [False, True])
def test_ed_protected_pair_and_probe(seed, mode, rotate):
    ed = pytest.importorskip("glc_ed.contour")
    np = pytest.importorskip("numpy")
    r, h0, physical, ops = ed_cell(seed, mode, rotate)
    # Construct both parity sectors directly using product coordinates.
    parity = np.array([int(bool(i) != bool(j)) for i, j in itertools.product(range(3), repeat=2)])
    even, odd = [np.eye(9)[:, parity == p] for p in (0, 1)]
    assert r["internal_symmetry"]["charge_certificates"]
    trace = sum(np.array([complex(*z) for z in row["coefficients"]])
                for row in r["hopping"] if row["a"] == row["b"])
    pair, = r["two_particle"]["interaction"]
    gaps = {"one": trace/2, "two": trace+np.array([complex(*z) for z in pair["coefficients"]])}
    for which, band in (("one", ed.level(0, 2, odd)), ("two", ed.level(1, 1, even))):
        c = ed.series(h0, physical, 4, ground=ed.level(0, 1, even),
                      excited=band, operators=ops).require()
        np.testing.assert_allclose(c["energy"], r.series("energy_per_cell").coefficients, atol=1e-10)
        np.testing.assert_allclose(c["gap"], gaps[which], atol=1e-10)
        for i, op in enumerate(ops):
            name = f"{which}_particle_weight_q0_probe{i}"
            np.testing.assert_allclose(c["weight", op, op], r.series(name).coefficients, atol=1e-10)


def test_auto_default_and_off():
    from test_local_python import compare_local_coefficients
    ordinary = grouped()
    assert "internal_symmetry" not in ordinary.request()["expansion"]
    r = ordinary.run()
    assert r["internal_symmetry"]["mode"] == "auto"
    assert r["internal_symmetry"]["charge_certificates"] == 2
    compare_local_coefficients(r, grouped(internal_symmetry="auto").run(threads=1))


def test_single_retained_upper_level():
    from test_local_python import compare_local_coefficients
    cfg = levels()
    cfg["expansion"].update(excitations=True, two_particle=False, excitation_levels=[[2]],
                            internal_symmetry=cyclic(1, 3, 2))
    r = glc.run(cfg, wave_storage="sparse")
    assert r["internal_symmetry"]["charge_certificates"]
    cfg["expansion"]["internal_symmetry"] = "off"
    compare_local_coefficients(r, glc.run(cfg, wave_storage="dense"))


def test_threefold_matrix_action_and_streamed_support_sum():
    np = pytest.importorskip("numpy")
    from test_local_python import compare_local_coefficients
    h = np.diag([0, 1, 2, 2, 2])
    h[2:, 2:] += 1
    x = np.zeros((5, 5))
    x[0, 1] = x[1, 0] = 1
    ops = {"x": x.tolist()}
    for i in range(3):
        y = x.copy()
        y[0, 2+i] = y[2+i, 0] = 1
        ops[str(i)] = y.tolist()
    model = glc.model()
    a = model.add_local(h.tolist(), ops)
    # Different factorizations on reversed bonds. The complete sum
    # is invariant even though individual coefficients do not match.
    for i in range(3):
        for j in range(2**i):
            model.add_product(a, str(i), a, str(i), [(-1)**j], 2.**(-3-i))
    g = dict(name="c", local=[dict(permutation=[0, 1, 3, 4, 2])])
    calc = glc.local_product(model, order=3, internal_symmetry=explicit(g))
    calc.add_two_particle()
    cfg = calc.request()
    r = glc.run(cfg, wave_storage="sparse")
    assert r["internal_symmetry"]["charge_certificates"] == 3
    q = r["local_frames"][0]["internal_charges"]["c"]
    assert q[:2] == [0, 0] and sorted(q[2:4]) == [1, 2] and q[4] == 0
    assert np.max(abs(rotation(r).imag)) > .4
    compare_local_coefficients(r, glc.run(dict(cfg, limits=dict(compact_states=False))))
    cfg["model"]["products"][0]["coefficient"] += 2**-51
    with pytest.raises(ValueError, match="interaction"):
        glc.run(cfg)


@pytest.mark.parametrize("where", ["h0", "v"])
def test_weak_entry_exact_rejection(where):
    cfg = levels()
    site = cfg["model"]["sites"][0]
    matrix = site.setdefault(where, [[0]*3 for i in range(3)])
    matrix[1][2] = matrix[2][1] = 2**-80
    cfg["expansion"]["internal_symmetry"] = cyclic(1, 3, 2)
    with pytest.raises(ValueError, match="phase.*block"):
        glc.run(cfg)


def test_unsupported_routes_and_invalid_integer_labels():
    for invalid in (True, 1.0, 2**40, -2**40):
        cfg = levels()
        cfg["expansion"]["internal_symmetry"] = cyclic(0, 2, invalid)
        with pytest.raises(ValueError):
            glc.run(cfg)
    for change in [dict(kind="high_temperature"), dict(kind="ising"),
                   dict(arithmetic="rational")]:
        cfg = grouped(internal_symmetry=explicit(cycle())).request()
        cfg["expansion"].update(change)
        with pytest.raises(ValueError, match="internal_symmetry"):
            glc.run(cfg)



def test_native_inspection_and_saved_request(tmp_path):
    import json
    import os
    import subprocess
    binary = os.environ.get("GLC_TEST_BINARY")
    if not binary:
        pytest.skip("Set GLC_TEST_BINARY to exercise the CLI")
    calc = grouped()
    path = tmp_path / "tube.json"
    path.write_text(json.dumps(glc.native_input(calc.request())))
    expected = glc.symmetry(path, internal=True)
    assert expected == glc.symmetry(calc.request(), internal=True)
    cmd = [binary, "symmetry", str(path), "--internal"]
    actual = json.loads(subprocess.check_output(cmd))
    assert expected == actual
    r = json.loads(subprocess.check_output([binary, "run", str(path)]))
    native = calc.run()
    assert r["internal_symmetry"] == native["internal_symmetry"]
    assert r["two_particle"]["interaction"] == native["two_particle"]["interaction"]
    assert r["hopping"] == native["hopping"]


def test_disconnected_cells_and_threads():
    from test_local_python import compare_local_coefficients
    cfg = levels()
    cfg["expansion"]["internal_symmetry"] = cyclic(1, 3, 2)
    # Equivalent independent chains in a 2D geometry. Exact cancellation
    # on reversed y bonds must not connect their Hamiltonian components.
    cfg["model"]["dimension"] = 2
    cfg["expansion"]["momenta"] = [[.17, .1]]
    for delta, sign in [([0, 1], 1), ([0, -1], -1)]:
        cfg["model"]["products"].append(dict(a=0, left="x", b=0, right="x",
                                             delta=delta, coefficient=sign*.5))
    r = glc.run(cfg, threads=2 if glc.has_openmp else 1)
    cfg["model"]["products"] = cfg["model"]["products"][:-2]
    cfg["limits"].update(local_graphs=False, kernel_cache_bytes=0)
    other = glc.run(cfg, threads=1)
    # Pair rows use a request-specific numbering. Match both legs of
    # each matrix and the source rows by their physical pair labels.
    def relabel(result):
        out = glc.Result(result.to_dict())
        pair = out["two_particle"]
        labels = pair["pair_types"]
        for row in pair["interaction"]:
            for key in ("row", "column"):
                row[key] = labels[row[key]]
        for probe in pair["probes"]:
            for row in probe["transition_amplitudes"]:
                row["row"] = labels[row["row"]]
        return out
    compare_local_coefficients(relabel(r), relabel(other))


@pytest.mark.parametrize("seed", [1, 72, 182])
def test_exact_rotation_keeps_both_weights(seed):
    # Keep a direct change-of-basis test even without glc_ed installed.
    original = ed_cell(seed, "dense")[0]
    rotated = ed_cell(seed, "sparse", rotate=True)[0]
    assert original.series_names == rotated.series_names
    for key in original.series_names:
        assert rotated.series(key).coefficients == pytest.approx(
            original.series(key).coefficients, abs=1e-13, rel=1e-13)


def test_additive_charge_with_an_identity_on_a_different_block():
    from test_local_python import compare_local_coefficients
    m = glc.model()
    a = m.add_local([[0, 0, 0], [0, 1, 0], [0, 0, 2]],
                    {"x": [[0, 1, 0], [1, 0, 0], [0, 0, 0]]})
    b = m.add_local([[0, 0], [0, 1]], {"z": [[0, 1j], [-1j, 0]]})
    m.add_product(a, "x", b, "z", [0], .125)
    m.add_product(b, "z", a, "x", [1], .25)
    g = dict(name="number", local=[dict(charges=[-2, -2, 1]), dict(identity=True)])
    calc = glc.local_product(m, order=3, internal_symmetry=explicit(g))
    calc.add_two_particle()
    r = calc.run()
    report = r["internal_symmetry"]
    assert report["charge_certificates"]
    assert report["generators"][0]["modulus"] == 0
    cfg = calc.request()
    cfg["expansion"]["internal_symmetry"] = "off"
    cfg["limits"] = dict(compact_states=False)
    compare_local_coefficients(r, glc.run(cfg))
