"""Projected pair spectra against analytic, finite-box and independent ED controls."""
import json
from pathlib import Path
import runpy
import sys

import pytest

import glc
from glc.experimental import coupled, pair_green

np = pytest.importorskip("numpy")
root = Path(__file__).resolve().parents[1]
tensor = np.diag([1., -1., 0.])


def xxz(t=.5, spin=.5, dim=1, reference="high_field", response=True):
    m = glc.model(glc.unit_cell(*np.eye(dim).tolist()), field=[0, 0, 2])
    a = m.add_spin(spin)
    for d in np.eye(dim, dtype=int).tolist():
        bond = m.cell.bond(a, a, d)
        m.add_exchange(bond, np.diag([-t, -t, -1]))
    c = (glc.high_field(m, order=2) if reference == "high_field" else
         glc.ising(m, axes={a: [0, 0, 1]}, order=4, algorithm="clusters"))
    c.add_two_particle()
    if response:
        c.add_dynamical_structure_factor({"d": glc.bond_operator(bond, tensor)})
    return c.run(threads=1)


def curve(point):
    return np.array(point["response"]["structure_factor"]) @ [1, 1j]


@pytest.fixture(params=["pair", "coupled"])
def saved_spectrum(request, tmp_path):
    path = tmp_path / "series.json"
    if request.param == "pair":
        xxz().save(path)
        r = glc.Result.load(path)
        return r, r.pair_spectrum
    chain = runpy.run_path(str(root / "tests/test_coupled.py"))["chain"]
    coupled(chain(3), threads=1).save(path)
    r = glc.experimental.CoupledResult.load(path)
    return r, r.spectrum


def test_solver_selection(saved_spectrum, monkeypatch):
    r, evaluate = saved_spectrum
    q = [[.29], [0]]
    opts = dict(at=.4, order=2, frequencies=[1.1, 4.4], eta=.12)
    default = evaluate(q, cutoff=9, **opts)
    assert default == evaluate(q, solver="box", cutoff=9, mesh=32, max_dimension=2048, **opts)
    assert all("box_energies" in point for point in default)

    def no_box(*args):
        pytest.fail("projected solver fell back to box diagonalization")

    monkeypatch.setattr(glc._native, "pair_spectrum_json", no_box)
    monkeypatch.setattr(glc._native, "coupled_spectrum_json", no_box)
    projected = evaluate(q, solver="green", **opts)
    assert projected == pair_green(r, q, **opts)
    for point in projected:
        assert isinstance(point, glc.pairs.projected_spectrum)
        assert point["algorithm"] == "pair_green" and point["mesh_converged"]
        assert "box_energies" not in point and "groups" not in point["response"]
        copy = glc.pairs.projected_spectrum(json.loads(json.dumps(point)))
        assert copy.poles == point.poles
        assert copy.spectrum(point.probes[0]) == point.spectrum(point.probes[0])
    assert not evaluate(q, solver="green", find_poles=False, **opts)[0]["poles_searched"]


def test_solver_options_are_exclusive(saved_spectrum):
    _, evaluate = saved_spectrum
    with pytest.raises(ValueError, match="cutoff"):
        evaluate([[0]])
    with pytest.raises(ValueError, match="solver"):
        evaluate([[0]], solver="automatic", cutoff=9)
    for arg in (dict(cutoff=9), dict(max_dimension=2048)):
        with pytest.raises(ValueError, match="box"):
            evaluate([[0]], solver="green", **arg)
    for arg in (dict(tolerance=1e-8), dict(max_mesh=64), dict(max_workspace_bytes=1024),
                dict(find_poles=False)):
        with pytest.raises(ValueError, match="green"):
            evaluate([[0]], cutoff=9, **arg)


def test_optional_numpy_dependency(monkeypatch):
    import glc._pair_green

    r = xxz()
    monkeypatch.delattr(glc, "_pair_green")
    monkeypatch.delitem(sys.modules, "glc._pair_green")
    monkeypatch.setitem(sys.modules, "numpy", None)
    with pytest.raises(ImportError, match="requires NumPy"):
        r.pair_spectrum([[0]], solver="green")
    assert r.pair_spectrum([[0]], cutoff=9)[0]["box_energies"]


@pytest.mark.parametrize("reference", ["high_field", "ising"])
@pytest.mark.parametrize("t", [.14, .5, .98])
def test_analytic_chain(reference, t):
    r = xxz(t, reference=reference)
    path = [[0], [.19], [.5], [1.19]]
    for (q,), point in zip(path, r.pair_spectrum(path, solver="green"), strict=True):
        assert point["algorithm"] == "pair_green" and point["mesh_converged"]
        assert point["channels"] == 2 and point["excluded"] == 1
        pole, = point.bound_states
        x = (t*np.cos(np.pi*q))**2
        assert pole.energy == pytest.approx(5-x, rel=0, abs=1e-12)
        assert pole.weight("d") == pytest.approx((1-x)/4, rel=0, abs=2e-12)
        assert point.total_weight("d") == pytest.approx(.25)


def test_weak_and_absent_poles():
    p, = pair_green(xxz(.98), [[0]], max_mesh=32)
    assert not p["mesh_converged"] and not p.poles
    assert len(p.unresolved) == 1 and p.unresolved[0].candidates[0]["edge_distance"] == 0
    p, = pair_green(xxz(1.2), [[0]])
    assert p["mesh_converged"] and not p.poles
    # At zero coupling the free Hamiltonian is flat and the pair interaction vanishes.
    p, = pair_green(xxz(), [[.27]], at=0, frequencies=[4.], eta=.1)
    assert not p.poles and p["channels"] == 1
    assert p.spectrum("d") == pytest.approx([.25/(np.pi*.1)])


def test_native_defaults_and_precision():
    model = dict(sites=[dict(spin=.5)], field=[0, 0, 2],
                 bonds=[dict(a=0, b=0, delta=[1], J=np.diag([-.5, -.5, -1]).tolist())])
    cfg = dict(model=model, expansion=dict(kind="high_field", order=2, two_particle=True))
    r = glc.run(cfg, threads=1)
    p, = pair_green(r, [[0]])
    assert p.bound_states[0].energy == pytest.approx(4.75)
    if glc.has_quad:
        quad = glc.run(cfg, arithmetic="quad", threads=1)
        with pytest.raises(ValueError, match="quad"):
            pair_green(quad, [[0]])


@pytest.mark.parametrize("s", [.5, 1, 1.5])
def test_multiband_complex_hopping_and_mixed_occupations(s, tmp_path):
    m = glc.model(field=[0, 0, 2])
    a, b = m.add_spin(.5, [.15]), m.add_spin(s, [.65])
    bonds = [m.cell.bond(a, b, [0]), m.cell.bond(b, a, [1])]
    for i, link in enumerate(bonds):
        m.add_exchange(link, np.array([[.24, .08, 0], [-.08, .24, 0], [0, 0, -1]])*(1-.25*i))
    c = glc.high_field(m, order=2)
    c.add_two_particle()
    c.add_dynamical_structure_factor({f"d{i}": glc.bond_operator(link, tensor)
                                      for i, link in enumerate(bonds)})
    path = tmp_path / "result.json"
    c.run(threads=1).save(path)
    r = glc.Result.load(path)
    opts = dict(at=.75, frequencies=np.linspace(3, 8, 33), eta=.17)
    p, = pair_green(r, [[.31]], max_mesh=128, **opts)
    d, = r.pair_spectrum([[.31]], cutoff=22, **opts)
    assert p["excluded"] == (2 if s == .5 else 1)
    assert p["response"]["mesh_converged"]
    np.testing.assert_allclose(curve(p), curve(d), atol=2e-10, rtol=0)
    if s > .5:
        assert np.max(abs(curve(p).imag)) > .001
    assert np.linalg.eigvalsh(curve(p)).min() > -1e-13
    mixed, = pair_green(r, [[.31]], probes={"a": {"d0": 1, "d1": 2j}},
                        find_poles=False, **opts)
    z = np.array([1, 2j])
    assert not mixed["poles_searched"] and mixed["mesh_converged"]
    np.testing.assert_allclose(mixed.spectrum("a"), z.conj() @ curve(p) @ z, atol=1e-12)


def test_local_ladder_multiplets_and_normalization():
    ladder = runpy.run_path(str(root / "tests/test_local_python.py"))["ladder"]
    probe = dict(kind="components", components=[
        dict(a=0, left="S0.z", b=0, right="S0.z", delta=[1])])
    r = glc.run(ladder(1).request(order=2, two_particle=True, probes=[probe],
                                  momenta=[[0]], limits=dict(max_states=512)), threads=1)
    p, = pair_green(r, [[.21]], at=.1)
    d, = r.pair_spectrum([[.21]], at=.1, cutoff=5)
    assert p["excluded"] == 6 and p["mesh_converged"]
    assert [g.multiplicity for g in p.poles] == [1, 3, 5]
    name, = p.probes
    assert p.total_weight(name) == pytest.approx(1/32)
    np.testing.assert_allclose([(g.energy, g.weight(name)) for g in p.poles],
                               [(g.energy, g.weight(name)) for g in d.poles], atol=1e-12, rtol=0)


def test_internal_gaps():
    rhombic = runpy.run_path(str(root / "examples/python/particle_grading.py"))["rhombic"]
    with pytest.warns(UserWarning, match="Explicit particle grading"):
        r = glc.run(rhombic(4), threads=1)
    p, = pair_green(r, [[0]], at=.1)
    d, = r.pair_spectrum([[0]], cutoff=10, at=.1)
    assert [g.status for g in p.poles] == ["in_gap", "in_gap"]
    np.testing.assert_allclose([(g.energy, g.weight("Sz")) for g in p.poles],
                               [(g.energy, g.weight("Sz")) for g in d.poles], atol=1e-12, rtol=0)


@pytest.mark.parametrize("dim", [2, 3])
def test_lattice_projection(dim):
    r = xxz(.08, dim=dim)
    q = [.11, -.27, .16][:dim]
    p, = pair_green(r, [q], mesh=5, max_mesh=40)
    d, = r.pair_spectrum([q], cutoff=6 if dim == 2 else 3, mesh=16)
    assert p["mesh_converged"] and len(p.poles) == dim
    np.testing.assert_allclose([x.energy for x in p.poles], [x.energy for x in d.poles],
                               rtol=0, atol=1e-6)


def test_complex_honeycomb():
    cfg = glc.load_example("kitaev_111")
    cfg["expansion"].update(two_particle=True, order=4, evaluate_at=.2)
    cfg["symmetry"]["enabled"] = False
    r = glc.run(cfg, threads=1)
    q = [1/3, -1/3]
    p, = pair_green(r, [q], at=.2)
    d, = r.pair_spectrum([q], at=.2, cutoff=4, mesh=32)
    assert p["mesh_converged"] and [x.status for x in p.poles] == ["antibound"]*3
    np.testing.assert_allclose([x.energy for x in p.poles], [x.energy for x in d.poles],
                               rtol=0, atol=8e-5)
    refined, = pair_green(r, [q], mesh=24, max_mesh=96, tolerance=1e-11, at=.2)
    np.testing.assert_allclose([x.energy for x in p.poles], [x.energy for x in refined.poles],
                               rtol=0, atol=2e-12)


def test_joint_surface_green_function_and_conversion(tmp_path):
    chain = runpy.run_path(str(root / "tests/test_coupled.py"))["chain"]
    r = coupled(chain(4), threads=1)
    path = tmp_path / "joint.json"
    r.save(path)
    r = glc.experimental.CoupledResult.load(path)
    z = 1.4+.2j
    root_z = np.sqrt((z-2)**2 - 4*.4**2)
    surface = (z-2-np.copysign(1, root_z.imag)*root_z)/(2*.4**2)
    single = 1/(z-1.4-.05**2*surface)
    g = np.array([[single, .05*single*surface],
                  [.05*single*surface, surface+.05**2*surface**2*single]])
    p, = r.spectrum([[0]], solver="green", order=1, frequencies=[z.real], eta=z.imag)
    np.testing.assert_allclose(curve(p)[0], -g.imag/np.pi, atol=1e-12, rtol=0)
    opts = dict(at=.8, frequencies=np.linspace(.4, 3, 35), eta=.14)
    p, = pair_green(r, [[.17]], **opts)
    d, = r.spectrum([[.17]], cutoff=90, **opts)
    assert p["mesh_converged"]
    np.testing.assert_allclose(curve(p), curve(d), atol=1e-12, rtol=0)


@pytest.mark.parametrize("kwargs", [
    dict(mesh=1), dict(max_mesh=16), dict(mesh=2), dict(at=np.inf), dict(tolerance=-1),
    dict(max_workspace_bytes=1024), dict(max_workspace_bytes=2**16, mesh=4096),
    dict(order=3), dict(order=-1), dict(find_poles=False), dict(eta=.4),
    dict(frequencies=[1]), dict(frequencies=[np.nan], eta=.1),
    dict(frequencies=[0], eta=0),
])
def test_guards(kwargs):
    with pytest.raises(ValueError):
        pair_green(xxz(), [[0]], **kwargs)


def test_no_sources_or_invalid_momenta():
    with pytest.raises(KeyError, match="missing"):
        pair_green(xxz(), [[0]], probes={"d": "missing"})
    r = xxz(response=False)
    p, = pair_green(r, [[0]])
    assert p.poles[0].energy == pytest.approx(4.75)
    with pytest.raises(ValueError):
        p.poles[0].weight("d")
    with pytest.raises(ValueError):
        pair_green(r, [[0]], frequencies=[1], eta=.1)
    for path in ([], [[np.nan]], [[]], [[0]*4]):
        with pytest.raises(ValueError):
            pair_green(r, path)
    with pytest.raises(ValueError):
        pair_green(None, [[0]])


def _ed_lines(ed, system, ops, sites, grid, eta):
    lines = [row for row in ed.spectrum(system.h, operators=ops)
             if row["gap"] > 0 and sum(row["weights"][k, k].real for k in ops) > 1e-11]
    energies = np.array([row["gap"] for row in lines])
    weights = np.array([[[row["weights"][u, v] for v in ops] for u in ops]
                        for row in lines])/sites
    kernel = (eta/np.pi)/((grid[:, None]-energies)**2+eta**2)
    return energies, weights, np.einsum("wn,nij->wij", kernel, weights)


def _compare_ed(point, energies, weights, spectrum):
    assert point["mesh_converged"]
    visible = [g for g in point.poles if sum(g.weight(k) for k in point.probes) > 1e-11]
    np.testing.assert_allclose([g.energy for g in visible], energies, atol=2e-11, rtol=0)
    residues = np.array([g.candidates[0]["tensor"] for g in visible]) @ [1, 1j]
    np.testing.assert_allclose(residues, weights, atol=2e-11, rtol=0)
    np.testing.assert_allclose(curve(point), spectrum, atol=2e-11, rtol=0)


@pytest.mark.parametrize("make", [glc.high_field, glc.local_product])
@pytest.mark.parametrize("seed", [23, 47, 102])
def test_signed_interactions_against_ed(make, seed):
    ed = pytest.importorskip("glc_ed")
    from glc_ed.bridge import to_glc

    rng = np.random.default_rng(seed)
    lattice = ed.lattice([1], field=[0, 0, 2.])
    lattice.add_spin(.5)
    u, v, d = rng.uniform(.16, .35, 3)
    lattice.add_exchange(0, 0, [1], [[u, d, 0], [-d, u, 0], [0, 0, -v]])
    graph = lattice.finite_cluster([4])
    system = ed.system(graph)
    m, a = to_glc(graph)
    q = rng.uniform(-.5, .5)
    ops, probes = {}, {}
    for i, bond in enumerate(graph.bonds[:2]):
        name = f"p{i}"
        center = (graph.sites[bond.a].position[0]+graph.sites[bond.b].position[0])/2
        ops[name] = np.exp(2j*np.pi*q*center)*system.exchange(bond.a, bond.b, tensor)
        probes[name] = glc.bond_operator(m.cell.bond(a[bond.a], a[bond.b], [0]), tensor)
    grid, eta = np.linspace(3, 6, 51), .041
    expected = _ed_lines(ed, system, ops, 4, grid, eta)
    c = make(m, order=2)
    c.add_two_particle()
    c.add_dynamical_structure_factor(probes)
    p, = pair_green(c.run(threads=1), [[q]], mesh=4, max_mesh=8, frequencies=grid, eta=eta)
    _compare_ed(p, *expected)


@pytest.mark.parametrize("seed", [7, 17, 37])
def test_joint_conversion_against_ed(seed):
    ed = pytest.importorskip("glc_ed")
    from glc_ed.bridge import to_glc

    # The transverse fields cancel vacuum creation exactly. The remaining
    # one- and two-particle states mix, exhausting the excited Hilbert space.
    x, y, u, d = np.random.default_rng(seed).uniform(.02, .13, 4)
    lattice = ed.lattice([1])
    lattice.add_spin(.5, [.1], field=[x/2, 0, 1.6])
    lattice.add_spin(.5, [.7], field=[0, y/2, 1.6])
    lattice.add_exchange(0, 1, [0], [[u, d, x], [-d, u, 0], [0, y, -.3]])
    graph = lattice.finite_cluster([1])
    m, sites = to_glc(graph)
    system = ed.system(graph)
    q = [.33]
    ops = dict(x=system.probe([1, 0, 0], momentum=q),
               pair=np.exp(2j*np.pi*q[0]*.4)*system.exchange(0, 1, tensor))
    grid, eta = np.linspace(1, 4, 30), .08
    expected = _ed_lines(ed, system, ops, 2, grid, eta)
    c = glc.high_field(m, order=1, reference_fields=[[0, 0, 1.6]]*2)
    pair = glc.bond_operator(m.cell.bond(*sites, [0]), tensor)
    c.add_dynamical_structure_factor(dict(x=glc.spin("x"), pair=pair))
    p, = pair_green(coupled(c, threads=1), [q], mesh=4, max_mesh=8, frequencies=grid, eta=eta)
    _compare_ed(p, *expected)


@pytest.mark.parametrize("seed", [3, 7, 15])
def test_finite_quadrature_against_physical_ring(seed):
    ed = pytest.importorskip("glc_ed")
    length = 6
    x, d, j = np.random.default_rng(seed).uniform(-.5, .5, 3)
    mat = [[x, d, 0], [-d, x, 0], [0, 0, j]]
    lattice = ed.lattice([1], field=[0, 0, 2.])
    lattice.add_spin(.5)
    lattice.add_exchange(0, 0, [1], mat)
    system = ed.system(lattice.finite_cluster([length], periodic=True))
    q = [2/length]
    op = sum(np.exp(2j*np.pi*q[0]*(i+.5))*system.exchange(i, (i+1) % length, tensor)
             for i in range(length))
    grid, eta = np.linspace(1.5, 6, 29), .07
    _, _, expected = _ed_lines(ed, system, {"d": op}, length, grid, eta)
    m = glc.model(field=[0, 0, 2])
    a = m.add_spin(.5)
    link = m.cell.bond(a, a, [1])
    m.add_exchange(link, mat)
    c = glc.high_field(m, order=2)
    c.add_two_particle()
    c.add_dynamical_structure_factor({"d": glc.bond_operator(link, tensor)})
    # Q/2 is on the six-site ring mesh. The last quadrature should match
    # that ring exactly even when the thermodynamic spectrum needs refinement.
    p, = pair_green(c.run(threads=1), [q], mesh=3, max_mesh=6, frequencies=grid,
                    eta=eta, find_poles=False)
    assert p["mesh"] == length and not p["mesh_converged"]
    np.testing.assert_allclose(curve(p), expected, atol=1e-12, rtol=0)
