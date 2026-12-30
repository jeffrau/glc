"""Vector block expansion checked against conventional cluster series."""
from fractions import Fraction as F
from functools import partial
import json
import math
import os
import random
import subprocess

import pytest

import glc

blocks = partial(glc.high_temperature, algorithm="renormalized")
modes = ["floating"] + (["rational"] if glc.has_exact else []) + (["quad"] if glc.has_quad else [])
exact = pytest.mark.skipif(not glc.has_exact, reason="requires GMP")
workers = 3 if glc.has_openmp else 1
x, y, z = glc.spin_components()
X, Y, Z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
J = [[1, 2, 0], [-1, 0, 1], [1, -1, 1]]
K = [[0, -1, 0], [1, 0, 2], [0, -2, 0]]


def same(left, right):
    assert set(left.series_names) == set(right.series_names)
    if left["arithmetic"] == "rational":
        assert left.to_dict()["series"] == right.to_dict()["series"]
    else:
        for name in left.series_names:
            a, b = left.series(name), right.series(name)
            assert (a.order, a.variable) == (b.order, b.variable)
            assert a.coefficients == pytest.approx(b.coefficients, rel=2e-13, abs=2e-13), name


def check(m, p, mode, probe=None, degree=2, *, symmetry=False, reference=False):
    results = []
    for algorithm in ("clusters", "renormalized"):
        kwargs = {}
        if algorithm == "clusters" and reference:
            kwargs["limits"] = dict(classical_reference=True, selection_rules=False,
                                    thermal_graphs=False)
        c = glc.high_temperature(m, algorithm=algorithm, order=p, arithmetic=mode,
                                 field_order=degree, symmetry=symmetry, **kwargs)
        if isinstance(probe, dict):
            c.add_observable(probe)
        elif probe is not None:
            c.add_observable("s", probe)
        results.append(c.run(threads=workers))
    old, new = results
    assert old["algorithm"] == "clusters" and new["algorithm"] == "renormalized"
    assert new["classical"]["kernel"] == "renormalized_vector"
    same(old, new)
    return new


def square(n, bonds=(-1, -1), field=None):
    cell = glc.unit_cell([1, 0], [0, 1])
    a = cell.add_site([0, 0])
    m = glc.model(cell, spin=glc.classical_spin(n), field=field)
    links = []
    for step, tensor in zip(([1, 0], [0, 1], [1, -1]), bonds):
        links.append(m.add_exchange(a, a, step, tensor))
    return m, links


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("n,p", [(2, 8), (3, 6), (4, 5), (5, 4)])
def test_uniform_component_response(mode, n, p):
    m, _ = square(n)
    probe = glc.spin([1]+[0]*(max(n, 3)-1))
    r = check(m, p, mode, probe, symmetry=glc.has_spglib)
    assert r["classical"]["placement"] == "walks"
    assert r["classical"]["cartesian_vertices"] == math.comb(n+p, p)
    assert r.susceptibility("s").coefficients[1:3] == pytest.approx([1/n, 4/n**2])


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("n,bonds", [
    (2, (J, J)), (2, (K, K)), (3, (J, K)), (3, (K, K)), (2, (1, J, K)),
    (3, ([[2, 0, 0], [0, -1, 0], [0, 0, 1]],) * 2),
])
def test_spin_space_anisotropy_and_directed_exchange(mode, n, bonds):
    m, _ = square(n, bonds, field=[1, 0, -1])
    r = check(m, 4, mode, glc.spin([1, -1, 1]), 4)
    symmetric = all(b == bonds[0] for b in bonds) and bonds[0] not in (J, K)
    assert r["classical"]["placement"] == ("walks" if symmetric else "weighted")
    assert r["classical"]["bipartite"] == (len(bonds) == 2)


@pytest.mark.parametrize("mode", modes)
def test_source_breaks_uniformity(mode):
    m, links = square(3)
    # The physical dot products alone would permit unrestricted walking.
    q = glc.bond_operator(links[0].bond.reversed(), J)
    r = check(m, 5, mode, q)
    assert r["classical"]["directed_matrices"] == 3
    assert r["classical"]["placement"] == "weighted"


@pytest.mark.parametrize("mode", modes)
def test_source_only_link_in_odd_cycle(mode):
    m = glc.model()
    a, b, c = [m.add_spin(glc.classical_spin(2)) for _ in range(3)]
    m.add_exchange(a, b, [0], J)
    m.add_exchange(b, c, [0], K)
    link = m.add_exchange(a, c, [0], 0)
    r = check(m, 5, mode, glc.bond_operator(link.bond, J), 4, reference=True)
    assert not r["classical"]["bipartite"]


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("kind", ["onsite", "moment", "bond"])
def test_distinct_local_spaces(mode, kind):
    m = glc.model(field=[0, 1, -1], mu_b=2)
    a = m.add_spin(glc.classical_ising(axis=[3, 4, 0]), onsite=x**3+2*z*z, g=2)
    b = m.add_spin(glc.classical_spin(2, embedding=[[1, 0], [0, 0], [0, 1]]),
                   onsite=x*z**3, field=[1, 0, 1])
    c = m.add_spin(glc.classical_heisenberg(), g=J, onsite=x*y+y**3)
    m.add_exchange(a, b, [0], J)
    m.add_exchange(b, c, [0], K)
    link = m.add_exchange(c, a, [1], J)
    op = {"onsite": glc.onsite([x+y**2, z*x, z**2+1]), "moment": glc.moment([1, 0, 1]),
          "bond": glc.bond_operator(link.bond.reversed(), J)}[kind]
    check(m, 5, mode, op, 4)


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("p", [2, 3, 5, 6])
def test_pressure_without_probe(mode, p):
    m, _ = square(2, (K, J))
    check(m, p, mode)


@pytest.mark.parametrize("mode", modes)
def test_odd_onsite_activation_without_field(mode):
    m = glc.model()
    a = m.add_spin(glc.classical_planar(), onsite=x*y*y)
    m.add_exchange(a, a, [1], J)
    check(m, 7, mode)


@pytest.mark.parametrize("mode", modes)
def test_no_exchange_and_sixth_derivative(mode):
    m = glc.model()
    m.add_spin(glc.classical_planar(), onsite=x**6 - x*y)
    m.add_spin(glc.classical_heisenberg(), onsite=z*z, field=[0, 0, 1])
    m.add_spin(glc.classical_ising(), onsite=2*z*z)
    r = check(m, 6, mode, glc.onsite([x, z**3, z+1]), 6)
    assert r["cluster_count"] == 0


@pytest.mark.parametrize("mode", [v for v in modes if v != "rational"])
def test_selected_mixed_sources(mode):
    m, links = square(2, (K, J), field=[1, 1, 0])
    ops = dict(x=glc.spin(X), q=glc.onsite([x*y]), b=glc.bond_operator(links[0].bond, J))
    full = check(m, 5, mode, ops)
    c = blocks(m, order=5, arithmetic=mode)
    c.add_expectation(ops)
    c.add_susceptibility("q", "b")
    c.add_susceptibility("x", "q")
    r = c.run()
    for key in ops:
        assert r.expectation(key).coefficients == full.expectation(key).coefficients
    for pair in (("q", "b"), ("x", "q")):
        assert r.susceptibility(*pair).coefficients == full.susceptibility(*pair).coefficients



@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("kind", ["uniform", "directed", "probe", "rectangular"])
def test_orbits_reverse_sites_and_source_matrices(mode, kind):
    m = glc.model()
    a = m.add_spin(glc.classical_heisenberg())
    b = m.add_spin(glc.classical_planar()) if kind == "rectangular" else a
    link = m.add_exchange(a, b, [1], J if kind in ("directed", "rectangular") else -1)
    op = glc.bond_operator(link.bond.reversed(), K) if kind == "probe" else glc.spin(X)
    # Only two parallel lines contribute. A symmetric one-site bond
    # already has one placement class. Otherwise the two orientations
    # are distinct labels but only one component sum is needed.
    r = check(m, 2, mode, op, reference=True)
    info = r["classical"]
    assert info["multiplicity_terms"] == (1 if kind == "uniform" else 2)
    assert info["component_sums"] == 1


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("couplings", [(-1, -1), (J, K), (J, J, -1)])
def test_orbit_weights_for_repeated_bonds_and_odd_cycles(mode, couplings):
    # A finite path or triangle keeps the unpruned reference inexpensive.
    m = glc.model(field=[1, 1, 0])
    sites = [m.add_spin(glc.classical_planar()) for _ in range(3)]
    links = [m.add_exchange(sites[i], sites[(i+1) % 3], [0], j)
             for i, j in enumerate(couplings)]
    op = glc.bond_operator(links[0].bond.reversed(), K)
    r = check(m, 6, mode, op, degree=4, reference=True)
    info = r["classical"]
    assert 0 < info["component_sums"] < info["multiplicity_terms"]


@pytest.mark.parametrize("seed", range(36))
def test_random_cells(seed):
    rng = random.Random(seed)
    mode = "rational" if glc.has_exact else "floating"
    model = glc.model()
    # Cycle between sign, tilted plane, sphere and explicit local axes.
    specs = [glc.classical_ising(axis=[0, 1, 0]), glc.classical_planar(normal=[1, 0, 0]),
             glc.classical_heisenberg(), glc.classical_spin(2, embedding=[[0, 1], [-1, 0], [0, 0]])]

    def draw():
        j = rng.randrange(-2, 3)
        return F(j, 3) if glc.has_exact else j / 3

    def vector():
        return [draw() for _ in range(3)]

    def tensor():
        return [vector() for _ in range(3)]

    sites = [model.add_spin(specs[(i+seed) % 4], g=tensor(),
                            field=vector() if seed % 4 else [0]*3,
                            onsite=draw()*x*y + draw()*z**(1+seed % 4))
             for i in range(3)]
    links = []
    for a, b, delta in ((0, 1, 0), (1, 2, 0), (2, 0, 1), (0, 2, 0)):
        raw = tensor()
        if rng.randrange(2):
            a, b, delta = b, a, -delta
            raw = list(zip(*raw))
        links.append(model.add_exchange(sites[a], sites[b], [delta], raw))
    probe = [glc.spin(vector(), weights=vector()), glc.moment(vector()),
             glc.onsite([x*y, z**3, y**2+1]), glc.bond_operator(links[-1].bond.reversed(), tensor())]
    check(model, 4+seed % 2, mode, probe[seed % 4], degree=4 if seed % 3 else 2)


@exact
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_exchange_triangle_trace(n):
    # In the beta^3 pressure only the triangle survives. Its coefficient
    # is -tr(J_ab J_bc J_ca)/n^3 per cell, before dividing by three sites.
    rng = random.Random(389+n)
    bonds = [[[rng.randrange(-2, 3) for j in range(n)] for i in range(n)] for _ in range(3)]
    u, v, w = bonds
    trace = sum(u[i][j]*v[j][k]*w[k][i]
                for i in range(n) for j in range(n) for k in range(n))
    assert trace != 0
    series = []
    for mask in range(8):
        model = glc.model()
        sites = [model.add_spin(glc.classical_spin(n)) for _ in range(3)]
        for i, j in enumerate(bonds):
            a, b = sites[i], sites[(i+1) % 3]
            if n == 2:
                j = [row+[0] for row in j]+[[0, 0, 0]]
            if mask & (1 << i):
                a, b, j = b, a, list(zip(*j))
            model.add_exchange(a, b, [0], j)
        r = blocks(model, order=3, arithmetic="rational").run()
        series.append(r.log_partition().coefficients)
        assert series[-1][3] == F(-trace, 3*n**3)
    assert len(set(series)) == 1


@exact
@pytest.mark.parametrize("n,p", [(2, 12), (3, 10), (4, 8), (5, 6)])
def test_chain_transfer_integral(n, p):
    # The vector eigenvalue divided by the scalar one is d log Z_bond / d beta.
    # Sum the geometric decay of spin correlations in both directions.
    m = glc.model()
    a = m.add_spin(glc.classical_spin(n))
    m.add_exchange(a, a, [1], -1)
    c = blocks(m, order=p, arithmetic="rational")
    c.add_observable("s", glc.spin([1]+[0]*(max(n, 3)-1)))
    r = c.run(threads=workers)
    partition = [F(1), F(0)]
    for k in range(2, p+1):
        partition.append(partition[k-2] / (k*(n+k-2)))
    ratio, reduced = [], []
    for k in range(p):
        ratio.append((k+1)*partition[k+1] - sum(partition[j]*ratio[k-j] for j in range(1, k+1)))
        reduced.append(int(k == 0)+ratio[k]+sum(ratio[j]*reduced[k-j] for j in range(1, k+1)))
    assert r.energy.coefficients == tuple(-v for v in ratio)
    assert r.susceptibility("s").coefficients == (0,)+tuple(v/n for v in reduced[:-1])


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("break_with", ["probe", "onsite", "field", "exchange", "bond", "none"])
def test_component_reflections_require_invariance_of_every_channel(mode, break_with):
    m = glc.model()
    a = m.add_spin(glc.classical_heisenberg(),
                   onsite=y*z if break_with == "onsite" else None,
                   field=Y if break_with == "field" else [0, 0, 0])
    link = m.add_exchange(a, a, [1], K if break_with == "exchange" else -1)
    op = glc.spin([1, 1, 0] if break_with == "probe" else X)
    if break_with == "bond":
        op = glc.bond_operator(link.bond, K)
    r = check(m, 5, mode, op)
    assert r["classical"]["component_reflections"] == {
        "probe": 1, "onsite": 0, "field": 1, "exchange": 0, "bond": 0, "none": 2,
    }[break_with]


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("p", [7, 8, 9])
def test_large_blocks_with_dressed_vertices_and_bond_sources(p, mode):
    # Nonzero fields allow odd vertex ranks. Repeated anisotropic bonds
    # exercise common prefixes of different lengths and beta orders.
    m = glc.model()
    a = m.add_spin(glc.classical_planar(), field=[1, -1, 0], onsite=x*y)
    b = m.add_spin(glc.classical_planar(), field=[0, 1, 0])
    link = m.add_exchange(a, b, [0], J)
    op = glc.bond_operator(link.bond.reversed(), K)
    r = check(m, p, mode, op, degree=4, reference=True)
    info = r["classical"]
    assert 0 < info["streamed_block_terms"] < info["monomials"]
    assert info["cached_vertex_products"] > 0


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_large_vertex_labels_and_worker_order(mode, heterogeneous):
    # Twenty local XY spaces at order four give 300 tensor indices.
    # The last three sites exercise the escape for indices >= 254.
    m = glc.model()
    for i in range(10):
        a = m.add_spin(glc.classical_planar(), field=[1, 0, 0])
        b = m.add_spin(glc.classical_planar(), onsite=x*y)
        m.add_exchange(a, b, [0], J if heterogeneous and i % 2 else -1)
    op = glc.spin([1, -1, 0])
    r = check(m, 4, mode, op, reference=True)
    assert r["classical"]["cartesian_vertices"] == 300
    assert r["classical"]["polynomial_accumulator"] in ("boost_flat", "std_unordered")
    one = blocks(m, order=4, arithmetic=mode)
    one.add_observable("s", op)
    a = one.run(threads=1)
    if mode == "quad":
        assert a.to_decimal_dict()["series"] == r.to_decimal_dict()["series"]
    else:
        assert a.to_dict()["series"] == r.to_dict()["series"]


@exact
def test_large_square_terms_fit_bounded_vertex_workspace():
    # The all-products recurrence needed over 23 MiB for the same input.
    m, _ = square(3)
    c = blocks(m, order=12, arithmetic="rational", limits={"max_local_workspace_bytes": 8 << 20})
    c.add_observable("m", glc.spin(X))
    r = c.run(threads=workers)
    assert r.log_partition().coefficients[-1] == F(-479360606, 27152760009375)
    assert r.susceptibility("m").coefficients[-1] == F(1159405664, 19892131875)
    info = r["classical"]
    assert 0 < info["local_bytes_estimate"] <= 8 << 20
    assert info["streamed_block_terms"] > 9 * info["monomials"] // 10


@exact
def test_high_order_xy_prefix_and_threads():
    m, _ = square(2)
    c = blocks(m, order=12, arithmetic="rational")
    c.add_observable("m", glc.spin(X))
    r = c.run(threads=workers)
    # Previously checked by both embedded Cartesian and Fourier calculations.
    assert r.log_partition().coefficients[-1] == F(-29239, 17694720)
    assert r.susceptibility("m").coefficients[-1] == F(2608499, 368640)
    same(r, c.run(threads=1))


@pytest.mark.parametrize("mode", modes)
def test_cli_and_archive(mode, tmp_path):
    m, _ = square(3, (K, J))
    c = blocks(m, order=4, arithmetic=mode)
    c.add_observable("s", glc.spin(X))
    assert "renormalized_vector" in c.describe()
    r = c.run()
    path = tmp_path/"r.json"
    r.save(path)
    same(r, type(r).load(path))
    same(r, glc.run(c.request()))
    if "GLC_TEST_BINARY" in os.environ:
        path.write_text(json.dumps(r.to_dict()["input"]))
        out = json.loads(subprocess.check_output([os.environ["GLC_TEST_BINARY"], "run", path]))
        assert out["series"] == r.to_dict()["series"]


def test_limits_and_unsupported_measurements():
    m, _ = square(3)
    for key in ("max_local_workspace_bytes", "max_support_workspace_bytes"):
        with pytest.raises((ValueError, RuntimeError), match="workspace"):
            blocks(m, order=10, limits={key: 32 << 10}).run()
    with pytest.raises((ValueError, RuntimeError), match="workspace|too many Cartesian"):
        blocks(square(20)[0], order=16).run()
    with pytest.raises((ValueError, RuntimeError), match="static_structure"):
        c = blocks(m, order=4)
        c.add_static_structure_factor({"s": glc.spin(X)}, momenta=[[0, 0]])
        c.run()
