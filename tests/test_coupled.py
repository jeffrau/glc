"""Synthetic controls for the experimental, joint one- and two-particle frame."""

import cmath
import json

import pytest
import glc

from glc.experimental import coupled, CoupledResult


@pytest.mark.parametrize("k", [1, -1])
def test_honeycomb_interference_in_the_high_field_limit(k):
    """Check relative spin phases against the three physical nearest neighbours."""
    from pathlib import Path
    import runpy

    root = Path(__file__).resolve().parents[1]
    example = runpy.run_path(str(root / "python/examples/coupled_kitaev_111.py"))
    calc = example["calculation"](1, k=k, shift=0)
    native = glc.native_input(calc.request())["model"]
    assert native["sites"] == glc.native_input(glc.load_example("kitaev_111"))["model"]["sites"]

    # On q=(u,u) the three bond displacements project to 2u/3,-u/3,-u/3.
    # The field-polarized spin trace is 1/2 per spin, split between the
    # two honeycomb eigenvectors. Reversing K interchanges their order.
    us = [0., .25, .5, 55/96, .75, 1.]
    result = coupled(calc, threads=1)
    points = result.spectrum([[u, u] for u in us], at=1e-6, mesh=8, cutoff=2)
    assert len(points) == len(us)
    for u, point in zip(us, points):
        z = cmath.exp(2j * cmath.pi * u/3)
        gamma = z**2 + 2/z
        interference = k * gamma.real / abs(gamma)
        weights = [sum(group["tensor"][a][a][0] for a in range(3))
                   for group in point["response"]["groups"][:2]]
        assert weights == pytest.approx([.25*(1-interference), .25*(1+interference)],
                                        rel=0, abs=1e-9)


def chain(order, g=0.05):
    """H0 counts excitations. Hopping is 0.2 and each conversion vertex is g/2."""
    m = glc.model()
    n = [[0, 0], [0, 1]]
    x = [[0, 1], [1, 0]]
    up = [[0, 1], [0, 0]]
    down = [[0, 0], [1, 0]]
    a = m.add_local(n, {"n": n, "x": x, "up": up, "down": down}, physical_spins=1)
    bond = m.cell.bond(a, a, [1])
    m.add_product(bond, "up", "down", 0.2)
    m.add_product(bond, "down", "up", 0.2)
    m.add_product(bond, "n", "x", g / 2)
    m.add_product(bond, "x", "n", g / 2)

    calc = glc.local_product(m, order=order)
    calc.add_dynamical_structure_factor({"x": glc.operator(a, "x"),
                                         "pair": glc.product(bond, "x", "x")})
    return calc


def test_chain_kernels_and_coherent_spectrum(tmp_path):
    c = chain(4)
    before = c.request()
    r = coupled(c, threads=1)
    assert before == c.request()
    assert r.probes == ("x", "pair")
    assert r["coupled"]["gauge"] == "centered_polar"
    assert "two_particle" not in r and "hopping" not in r
    assert r["coupled"]["forbidden_weight_residual"] < 1e-14
    g = .05
    pair = (0, 0, (1, 0, 0))
    for d in (0, 1):
        assert r.conversion[pair, 0, (d, 0, 0)] == pytest.approx(
            (0, g/2, 0, -3*g**3/32, -.05*g**3), abs=1e-14)
    origin = (0, 0, (0, 0, 0))
    assert r.single_block[origin][2] == pytest.approx(0)
    assert r.asymptotic_hopping[origin][2] == pytest.approx(-g*g/2)
    assert r.single_amplitudes["x"][origin][0] == 1
    assert r.pair_amplitudes["pair"][pair, 0, (0, 0, 0)][0] == 1

    # At first order the relative chain has onsite energy 2, hopping .4
    # and an endpoint attached with amplitude g. Use its exact surface
    # Green function, including interference of the two source columns.
    z = 1.4+.2j
    root = cmath.sqrt((z-2)**2-4*.4**2)
    surface = (z-2-(root if root.imag > 0 else -root))/(2*.4**2)
    single = 1/(z-1.4-g*g*surface)
    expected = [[single, g*single*surface],
                [g*single*surface, surface + g*g*surface**2*single]]
    options = dict(cutoff=90, order=1, frequencies=[z.real], eta=z.imag)
    p, = r.spectrum([[0]], **options)
    assert p["continuum"][0] == pytest.approx([1.2, 2.8])
    response = p["response"]
    assert response["sum_rule_residual"] < 1e-14
    for i in range(2):
        for j in range(2):
            resolvent = sum(complex(*a["tensor"][i][j])/(z-a["energy"])
                            for a in response["groups"])
            assert resolvent == pytest.approx(expected[i][j], abs=1e-12)
    mixed, = r.spectrum([[0]], probes={"sum": {"x": 1, "pair": 1}}, **options)
    actual = mixed["response"]["structure_factor"][0][0][0][0]
    assert actual == pytest.approx(-sum(map(sum, expected)).imag/cmath.pi)

    path = tmp_path / "coupled.json"
    r.save(path)
    with pytest.raises(ValueError, match="experimental"):
        glc.Result.load(path)
    assert CoupledResult.load(path).spectrum([[0]], **options) == [p]
    data = json.loads(path.read_text())
    data["coupled"]["gauge"] = "PCAT"
    with pytest.raises(ValueError):
        CoupledResult(data)
    with pytest.raises(ValueError):
        r.spectrum([[0]], cutoff=1)
    with pytest.raises(ValueError):
        r.spectrum([[0]], cutoff=5, max_dimension=5)
    with pytest.raises(ValueError):
        r.spectrum([[0]], cutoff=8, order=5)


def test_same_chain_in_spin_and_local_coordinates():
    m = glc.model(field=[-.05, 0, 1])
    a = m.add_spin(.5)
    b = m.cell.bond(a, a, [1])
    m.add_exchange(b, [[.4, 0, -.05], [0, .4, 0], [-.05, 0, 0]])
    c = glc.high_field(m, order=4, reference_fields=[[0, 0, 1]])
    c.add_dynamical_structure_factor({"x": glc.spin([2, 0, 0]),
                                     "pair": glc.bond_operator(b, [[2,0,0],[0,-2,0],[0,0,0]])})
    spin = coupled(c, threads=2 if glc.has_openmp else 1)
    local = coupled(chain(4), threads=1)
    for name in ("single_block", "asymptotic_hopping", "conversion", "interaction"):
        x, y = getattr(spin, name), getattr(local, name)
        zeros = (0,) * 5
        for key in x.keys() | y.keys():
            assert x.get(key, zeros) == pytest.approx(y.get(key, zeros), abs=1e-13)
    options = dict(cutoff=12, frequencies=[1.35], eta=.035)
    for s, t in zip(spin.spectrum([[0], [.23]], **options),
                    local.spectrum([[0], [.23]], **options)):
        assert s["box_energies"] == pytest.approx(t["box_energies"])
        for a, b in zip(s["response"]["structure_factor"][0], t["response"]["structure_factor"][0]):
            for x, y in zip(a, b):
                assert x == pytest.approx(y, abs=1e-13)


@pytest.mark.parametrize("shift", [None, 0, [.15, .18, .22]])
def test_against_exact_diagonalization(shift):
    # Decoupled three-spin cells. Evolve all eight states, then retain
    # exactly the six poles connected to one and two flips. The ground
    # state is dressed and the third excitation sector is virtual.
    np = pytest.importorskip("numpy")
    order = 5
    fields = [[.12, -.19, 1.05], [0, .13, 1.01], [-.15, .1, .89]]
    positions = [.1, .35, .8]
    m = glc.model()
    sites = [m.add_spin(.5, [p], field=h) for p, h in zip(positions, fields)]
    j = np.array([[.2, -.06, .31], [.11, -.07, .16], [.09, -.13, .17]])
    bonds = [m.cell.bond(sites[a], sites[b], [0]) for a, b in [(0,1),(1,2),(2,0)]]
    for scale, b in zip([1, -.7, .8], bonds):
        m.add_exchange(b, scale*j)
    if shift is None:
        c = glc.high_field(m, order=order, reference_fields=[[0,0,1]]*3)
    else:
        c = glc.ising(m, order=order, axes=[[0,0,1]]*3, auxiliary_field=shift)
    c.add_dynamical_structure_factor({"x": glc.spin([1,0,0]), "p": glc.bond_operator(bonds[0], j)})
    r = glc.experimental.coupled(c)
    pauli = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])/2
    def onsite(i, op):
        return np.kron(np.eye(2**i), np.kron(op, np.eye(2**(2-i))))
    s = [[onsite(i, a) for a in pauli] for i in range(3)]
    def exchange(i, k):
        return sum(j[a,b]*s[i][a]@s[k][b] for a in range(3) for b in range(3))
    h0 = -sum(a[2] for a in s)
    h = (exchange(0,1)-.7*exchange(1,2)+.8*exchange(2,0)
         - sum(f*a for field, site in zip(fields, s) for f, a in zip(field, site)))
    if shift is not None:
        h0 = np.diag(np.diag(h)) - sum(t*a[2] for t, a in zip(shift or [0]*3, s))
    q = .27
    x = sum(np.exp(2j*np.pi*q*p)*a[0] for p, a in zip(positions, s))
    pair = np.exp(2j*np.pi*q*(positions[0]+positions[1])/2)*exchange(0,1)
    errors = []
    for t in ([.12, .06] if shift is None else [.10, .05]):
        e, u = np.linalg.eigh(h0 + t*(h-h0))
        amp = u[:,1:7].conj().T @ np.column_stack([x@u[:,0],pair@u[:,0]])
        z = 1.2+.3j
        ed = amp.conj().T @ np.diag(1/(z-(e[1:7]-e[0]))) @ amp / 3
        point, = r.spectrum([[q]], cutoff=3, at=t)
        gs = point["response"]["groups"]
        gl = sum((np.array(g["tensor"]) @ np.array([1,1j]))/(z-g["energy"]) for g in gs)
        errors.append(np.max(np.abs(ed-gl)))
        assert abs(e[0]-r.series("energy_per_cell").evaluate(t)) < 3e-10
    assert errors[0] < 1e-9
    assert 58 < errors[0]/errors[1] < 70  # sixth-order remainder


def test_joint_ising_shared_exterior():
    # Two independently fluctuating leaves, both coupled by diagonal bonds
    # to a frozen centre. The pair (0,1) can mix with (1,2) via the single
    # at 1. A two-bond source sees the otherwise missing term at order two.
    np = pytest.importorskip("numpy")
    m = glc.model()
    fields = [[.45, .2, 1.2], [0, 0, 1], [-.37, .49, 1.15]]
    a, f, b = [m.add_spin(.5, [p], field=h) for p, h in zip([.1, .3, .8], fields)]
    bonds = [m.cell.bond(i, f, [0]) for i in [a, b]]
    for bond, j in zip(bonds, [.4, .25]):
        m.add_exchange(bond, [[0,0,0], [0,0,0], [0,0,j]])
    c = glc.ising(m, axes=[[0,0,1]]*3, order=5)
    c.add_dynamical_structure_factor({
        "xx": glc.bond_operator(bonds, [[4,0,0], [0,0,0], [0,0,0]])})
    r = coupled(c)
    d = (0, 0, 0)
    assert abs(r.interaction[(0, 1, d), (1, 2, d), d][2]) > .005

    pauli = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])/2
    s = [[np.kron(np.eye(2**i), np.kron(p, np.eye(2**(2-i)))) for p in pauli]
         for i in range(3)]
    h = (.4*s[0][2]@s[1][2] + .25*s[1][2]@s[2][2]
         - sum(x*op for field, site in zip(fields, s) for x, op in zip(field, site)))
    h0 = np.diag(np.diag(h))
    source = 4*s[1][0]@(s[0][0]+s[2][0])
    z = 2.05+.2j
    errors = []
    for t in [.1, .05]:
        e, u = np.linalg.eigh(h0 + t*(h-h0))
        amp = u[:,1:7].conj().T @ source @ u[:,0]
        ed = sum(abs(amp)**2/(z-(e[1:7]-e[0])))/3
        point, = r.spectrum([[0]], cutoff=1, at=t)
        gl = sum(complex(*g["tensor"][0][0])/(z-g["energy"])
                 for g in point["response"]["groups"])
        errors.append(abs(ed-gl))
    assert errors[1] < 5e-10
    assert 63 < errors[0]/errors[1] < 65


@pytest.mark.parametrize("spin", [.5, 1, 1.5])
def test_joint_ising_counterterm(spin):
    m = glc.model(field=[2,0,0])
    a = m.add_spin(spin)
    c = glc.ising(m, axes={a: [1,0,0]}, order=3, auxiliary_field={a: .7},
                  algorithm="clusters")
    c.add_dynamical_structure_factor({"y": glc.spin([0,1,0])})
    with pytest.raises(ValueError, match="auxiliary_field"):
        c.request()  # The ordinary pair route still rejects this split.
    r = coupled(c)
    assert r["auxiliary_field"] == [.7] and r["physical_lambda"] == 1
    assert r.series("energy_per_site").coefficients == pytest.approx([-2.7*spin, .7*spin, 0, 0])
    key = (0, 0, (0, 0, 0))
    for block in (r.single_block, r.asymptotic_hopping):
        assert block[key] == pytest.approx([2.7, -.7, 0, 0])
    point, = r.spectrum([[0]], cutoff=1)
    bright, = [g for g in point["response"]["groups"] if g["tensor"][0][0][0] > 1e-12]
    assert bright["energy"] == pytest.approx(2)
    assert bright["tensor"][0][0][0] == pytest.approx(spin/2)


def test_joint_ising_rotated_mixed_spins():
    # Change the frame independently on each site, including a spin double.
    # Only the physical spectra and the complex probe tensors are invariant.
    np = pytest.importorskip("numpy")
    z = np.array([0., 0., 1.])
    identity = np.eye(3)
    x = identity[[2, 0, 1]]
    y = identity[[1, 2, 0]]
    j = np.array([[.15, -.06, .12], [.09, -.08, .04], [.07, -.13, -.17]])

    def response(ra, rb, reuse):
        m = glc.model()
        a = m.add_spin(.5, [0], field=ra @ [.05, .03, 1.2])
        b = m.add_spin(1, [.4], field=rb @ [.03, -.02, 1.1])
        m.add_exchange(a, b, [0], ra @ j @ rb.T)
        m.add_exchange(b, a, [1], .5 * rb @ j @ ra.T)
        c = glc.ising(m, axes={a: ra@z, b: rb@z}, order=2,
                      auxiliary_field={b: .25, a: .2}, limits={"reuse_response": reuse})
        c.add_dynamical_structure_factor({
            "a": glc.spin(ra[:,0], weights=[1, 0]),
            "b": glc.spin(rb[:,1], weights=[0, 1])})
        r = coupled(c, threads=1)
        assert r["auxiliary_field"] == [.2, .25]
        point, = r.spectrum([[.21]], cutoff=5, at=.4)
        return sum((np.array(g["tensor"]) @ np.array([1,1j]))/(1.6+.2j-g["energy"])
                   for g in point["response"]["groups"])

    np.testing.assert_allclose(response(x, y, False), response(identity, identity, True),
                               atol=1e-12, rtol=1e-12)


def test_triangular_ising_resonance_and_shift(tmp_path):
    # Spin-half 120-degree order in rotating local frames. A separated
    # pair and an elementary triangle both cost 3J before adding t.
    import math
    sine = math.sqrt(3)/2
    m = glc.model(glc.unit_cell([1,0], [.5,sine], coordinates="fractional"))
    a = m.add_spin(.5)
    for delta, s in [([1,0], sine), ([0,1], -sine), ([-1,1], sine)]:
        m.add_exchange(a, a, delta, [[-.5,0,s], [0,1,0], [-s,0,-.5]])
    axes = {a: [0,0,1]}
    for t in [None, 0]:
        with pytest.raises(RuntimeError, match="reference resonance.*grade 2.*excluded.*energy 3"):
            coupled(glc.ising(m, axes=axes, order=2, auxiliary_field=t))
    c = glc.ising(m, axes=axes, order=2, auxiliary_field=.5)
    c.add_excitations()
    control = c.run(threads=1)
    c.add_dynamical_structure_factor(glc.cartesian_spins(prefix=""))
    r = coupled(c, threads=2 if glc.has_openmp else 1)
    assert r["coupled"]["reference"] == "ising"
    assert r["input"]["expansion"]["kind"] == "experimental_coupled_ising"
    assert r["coupled"]["one_frozen_solves"] and r["coupled"]["two_frozen_solves"]
    assert r["coupled"]["forbidden_weight_residual"] < 1e-13
    assert r.series("energy_per_site").coefficients == pytest.approx(control.energy.coefficients)
    zeros = (0,) * 3
    for k in control.hopping.keys() | r.asymptotic_hopping.keys():
        assert r.asymptotic_hopping.get(k, zeros) == pytest.approx(
            control.hopping.get(k, zeros), abs=1e-13)
    d = (0, 0, 0)
    pair = (0, 0, (1, 0, 0))
    assert r.single_block[0, 0, d][:2] == pytest.approx([2, -.5])
    assert r.interaction[pair, pair, d][0] == pytest.approx(-.5)
    assert abs(r.conversion[pair, 0, d][1]) == pytest.approx(sine/2)
    path = tmp_path / "triangular.json"
    r.save(path)
    point, = CoupledResult.load(path).spectrum([[.2,.1]], cutoff=6, mesh=8)
    assert point["response"]["sum_rule_residual"] < 1e-13


@pytest.mark.parametrize("spin", [.5, 1, 1.5])
def test_conserving_limit_and_doubles(spin):
    m = glc.model(field=[0, 0, 2])
    a = m.add_spin(spin)
    m.add_exchange(m.cell.bond(a, a, [1]), [[.3,0,0],[0,.3,0],[0,0,.1]])
    calc = glc.high_field(m, order=2)
    calc.add_dynamical_structure_factor({"x": glc.spin([1, 0, 0])})
    r = coupled(calc)
    assert all(abs(c) < 1e-14 for v in r.conversion.values() for c in v)
    if spin > .5:
        assert (0, 0, (0, 0, 0)) in r.pair_types
    point, = r.spectrum([[.5]], cutoff=6)
    bright, = [a for a in point["response"]["groups"] if a["tensor"][0][0][0] > 1e-12]
    assert bright["energy"] == pytest.approx(2 - .8*spin)
    assert bright["tensor"][0][0][0] == pytest.approx(spin/2)


def test_dimer_triplets_and_grouped_site_selection(tmp_path):
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(m.cell.bond(a, b, [0]), 1.)
    m.add_exchange(m.cell.bond(b, a, [1]), .15)
    c = glc.local_product(m, blocks=[[a, b]], order=2)
    c.add_two_particle(levels=[[1, 2, 3]])
    c.add_dynamical_structure_factor({"z": glc.spin([0, 0, 1])})
    r = coupled(c)
    assert len(r["excitation_flavors"]) == 3
    assert max(abs(x) for v in r.conversion.values() for x in v) == pytest.approx(.0375)
    original = r.spectrum([[.4]], cutoff=4, probes={"left": {("z", a): 1}})
    path = tmp_path / "triplets.json"
    r.save(path)
    restored = CoupledResult.load(path)
    assert restored.spectrum([[.4]], cutoff=4, probes={"left": {("z", 0): 1}}) == original


def test_square_translation_and_no_probes():
    cell = glc.unit_cell([1, 0], [0, 1])
    cell.add_site([0, 0])
    m = glc.model(cell, spin=.5, field=[-.1, 0, 1])
    m.add_exchange(glc.neighbours(cell), [[.12, 0, -.05], [0, .12, 0], [-.05, 0, .02]])
    r = coupled(glc.high_field(m, order=2, reference_fields=[[0, 0, 1]]))
    assert not r.probes
    for step in ((1, 0, 0), (0, 1, 0)):
        for cell in ((0, 0, 0), step):
            assert r.conversion[(0, 0, step), 0, cell][1] == pytest.approx(.025)
    a, b = r.spectrum([[.25, 0], [0, .25]], cutoff=3, mesh=8)
    assert len(a["box_energies"]) == 25
    assert a["box_energies"] == pytest.approx(b["box_energies"])
    assert "response" not in a


@pytest.mark.parametrize("skew", [0, 1])
def test_cylinder_axial_box_and_conversion_moments(skew):
    # This vacuum is exact. Acting on the plane wave produced by Sx, each edge
    # creates its two-spin state with amplitude g/2 from either endpoint.
    j, g, h = .12, .05, 2.
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[-2*g, 0, h])
    a = m.add_spin(.5)
    m.add_exchange(glc.neighbours(m.cell), [[j, 0, -g], [0, j, 0], [-g, 0, 0]])
    tube = glc.cylinder(m, axis=(1, 0), wrap=(skew, 3))
    calc = glc.high_field(tube.model, order=1, reference_fields=tube.repeat({a: [0, 0, h]}))
    calc.add_dynamical_structure_factor({"x": glc.spin([1, 0, 0])})
    result = coupled(calc, threads=1)
    qx = .125
    for k in (0, 1, 2):
        qy = (k-skew*qx)/3
        q = tube.momentum([qx, qy])
        phases = [cmath.exp(2j*cmath.pi*v) for v in (qx, qy)]
        mean = h + j*sum(p.real for p in phases)
        variance = (g/2)**2 * sum(abs(1+p)**2 for p in phases)
        for radius in (2, 4):
            point, = result.spectrum([q], cutoff=radius, mesh=8)
            # Three singles, three intracell pairs and nine per positive axial step.
            assert len(point["box_energies"]) == 6 + 9*radius
            groups = point["response"]["groups"]
            for power, expected in enumerate((1., 0., variance)):
                moment = sum(r["tensor"][0][0][0]*(r["energy"]-mean)**power for r in groups)
                assert moment == pytest.approx(expected/4, abs=1e-12)


def test_reference_and_resource_guards():
    m = glc.model()
    a = m.add_spin(.5, field=[0,0,1])
    b = m.add_spin(.5, field=[0,0,2])
    m.add_exchange(m.cell.bond(a, b, [0]), .1)
    m.add_exchange(m.cell.bond(b, a, [1]), .1)
    with pytest.raises(RuntimeError, match="reference resonance"):
        coupled(glc.high_field(m, order=2))
    with pytest.raises(ValueError, match="translations"):
        coupled(glc.high_field(m, order=2, symmetry=True))
    with pytest.raises(ValueError, match="workspace"):
        coupled(glc.high_field(m, order=2, limits={"max_pair_workspace_bytes": 1}))
    with pytest.raises(ValueError, match="clusters"):
        coupled(glc.ising(m, axes=[[0,0,1]]*2, order=2, algorithm="sites"))
    # A bare pair resonant with a discarded local level also fails.
    local = glc.model()
    site = local.add_local([[0,0,0],[0,1,0],[0,0,2]], {"x": [[0,1,0],[1,0,1],[0,1,0]]})
    local.add_product(local.cell.bond(site, site, [1]), "x", "x", .1)
    with pytest.raises(RuntimeError, match="resonance.*excluded"):
        coupled(glc.local_product(local, order=2))
    with pytest.raises(ValueError, match="dense"):
        coupled(glc.local_product(local, order=2, wave_storage="sparse"))
    calc = chain(2)
    calc.add_two_particle(momenta=[[0]])
    with pytest.raises(ValueError, match="saved result"):
        coupled(calc)


def _check_coupled_tables(reference, result):
    """Check embedded keys as well as every power, allowing explicit numerical zeros."""
    def same(a, b):
        zero = (0j,) * (reference.order + 1)
        for key in a.keys() | b.keys():
            assert a.get(key, zero) == pytest.approx(b.get(key, zero), abs=2e-13, rel=0)

    assert reference.probes == result.probes
    assert reference.order == result.order
    assert reference.series("energy_per_site").coefficients == pytest.approx(
        result.series("energy_per_site").coefficients, abs=2e-13, rel=0)
    for table in ("single_block", "asymptotic_hopping", "interaction", "conversion"):
        same(getattr(reference, table), getattr(result, table))
    for name in result.probes:
        same(reference.single_amplitudes[name], result.single_amplitudes[name])
        same(reference.pair_amplitudes[name], result.pair_amplitudes[name])


@pytest.mark.parametrize("ising,spin,probes,order", [
    (False, .5, "none", 3), (False, .5, "bond", 3), (False, 1, "site", 2),
    (True, .5, "site", 2),
])
def test_coupled_graph_reuse(ising, spin, probes, order):
    # Unequal oriented vertices and complex amplitudes expose transposition
    # errors. Some embeddings swap the order of the two local tensor factors.
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, 2])
    a = m.add_spin(spin)
    links = [m.cell.bond(a, a, delta) for delta in ([1, 0], [0, -1], [1, -1])]
    exchange = [[.09, -.04, .03], [.015, .07, -.06], [.05, .02, -.08]]
    m.add_exchange(links, exchange)

    def run(threads, **limits):
        if ising:
            c = glc.ising(m, axes={a: [0, 0, 1]}, auxiliary_field=.23, order=order,
                          algorithm="clusters", limits=limits)
        else:
            c = glc.high_field(m, reference_fields={a: [0, 0, 2.1]}, order=order, limits=limits)
        if probes != "none":
            ops = {"x": glc.spin([1, 0, 0]), "y": glc.spin([0, 1, 0])}
            if probes == "bond":
                ops["b"] = glc.bond_operator(links, [[0, .3, 0], [0, 0, .7], [.1, 0, 0]])
            c.add_dynamical_structure_factor(ops)
        return coupled(c, threads=threads)

    reference = run(1, excitation_graphs=False)
    result = run(4 if glc.has_openmp else 1, worker_batch_size=37)
    info = result["topological_graphs"]["pair"]
    assert info["reused"] > 0
    assert info["solves"] < reference["coupled"]["kernel_batching"]["evaluated_kernels"]
    assert max(abs(z.imag) for row in result.conversion.values() for z in row) > 1e-6
    assert result["coupled"]["forbidden_weight_residual"] < 1e-12
    _check_coupled_tables(reference, result)
    if ising:
        assert result["coupled"]["one_frozen_solves"] == reference["coupled"]["one_frozen_solves"] > 0
    if probes == "none":
        small = run(1, kernel_cache_bytes=1)
        assert small["topological_graphs"]["pair"]["entries"] == 0
        _check_coupled_tables(reference, small)


def test_coupled_linked_weights_with_mixed_sites_and_limited_cache():
    # Each unit cell has a double on one site only. Oriented bonds with
    # identical numerical operators can have different probe displacements.
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, 2])
    a = m.add_spin(.5, [0, 0])
    b = m.add_spin(1, [.25, .25])
    links = [m.cell.bond(a, b, v) for v in [[0, 0], [0, 1], [-1, 0], [1, 0]]]
    m.add_exchange(links, [[.08, .01, -.04], [.03, -.05, .02], [.02, .07, .01]])

    def solve(threads, **limits):
        c = glc.high_field(m, order=3, reference_fields={a: [0, 0, 2], b: [0, 0, 2.1]},
                           limits=limits)
        c.add_dynamical_structure_factor({"a": glc.spin([0, 1, 0], weights=[1, 0]),
                                         "b": glc.spin([1, 0, 0], weights=[0, 1])})
        return coupled(c, threads=threads)

    ref = solve(1, kernel_cache_bytes=0)
    workers = 3 if glc.has_openmp else 1
    shared = solve(workers)
    cached = shared["topological_graphs"]["pair"]
    batch = shared["coupled"]["kernel_batching"]
    assert cached["reused"] > cached["solves"] > 0
    assert batch["largest_kernel_batch"] <= batch["cluster_limit"]
    _check_coupled_tables(ref, shared)
    budget = cached["peak_estimated_bytes"] // 2
    partial = solve(workers, kernel_cache_bytes=budget, worker_batch_size=2,
                    max_pair_workspace_bytes=batch["largest_job_workspace_estimate"] * 2)
    stats = partial["topological_graphs"]["pair"]
    assert 0 < stats["reused"] < cached["reused"]
    assert stats["peak_estimated_bytes"] <= budget
    b = partial["coupled"]["kernel_batching"]
    assert b["largest_kernel_batch"] <= 2
    assert b["peak_batch_workspace_estimate"] <= b["workspace_target_bytes"]
    _check_coupled_tables(ref, partial)
