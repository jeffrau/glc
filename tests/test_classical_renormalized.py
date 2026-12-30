"""Free embeddings, vertex dressing and scalar thermal sources."""
from collections import Counter
from fractions import Fraction as F
from functools import partial
from itertools import product
import json
import math
import os
import random
import subprocess

import pytest

import glc

blocks = partial(glc.high_temperature, algorithm="renormalized")
sign = glc.classical_ising
x, y, z = glc.spin_components()
Z = [0, 0, 1]
modes = ["floating"] + (["rational"] if glc.has_exact else []) + (["quad"] if glc.has_quad else [])
exact = pytest.mark.skipif(not glc.has_exact, reason="requires GMP")
threads = 3 if glc.has_openmp else 1


def compare(m, p, mode, probes=None, *, field_order=2, symmetry=False, direct=False):
    results = []
    for algorithm in ("clusters", "renormalized"):
        limits = {"classical_reference": True} if direct and algorithm == "clusters" else {}
        c = glc.high_temperature(m, algorithm=algorithm, order=p, arithmetic=mode,
                                 field_order=field_order, limits=limits, symmetry=symmetry)
        if probes:
            c.add_observable(probes)
        results.append(c.run(threads=threads))
    old, new = results
    assert old["algorithm"] == "clusters" and new["algorithm"] == "renormalized"
    assert new["classical"]["kernel"] == "renormalized_scalar"
    assert old["classical"]["kernel"] in {"scalar_ising", "reference"}
    assert set(old.series_names) == set(new.series_names)
    if mode == "rational":
        assert old.to_dict()["series"] == new.to_dict()["series"]
    else:
        for name in old.series_names:
            a, b = old.series(name), new.series(name)
            assert a.order == b.order and a.variable == b.variable
            assert a.coefficients == pytest.approx(b.coefficients, abs=2e-13, rel=2e-13), name
    return new


def lattice(shape, j=-1, field=0):
    d = 3 if shape == "cubic" else 2
    cell = glc.unit_cell(*[[int(i == k) for i in range(d)] for k in range(d)])
    a = cell.add_site([0]*d)
    m = glc.model(cell, spin=sign(), field=[0, 0, field])
    steps = [[1, 0], [0, 1]]
    if shape == "tri":
        steps.append([1, -1])
    elif shape == "cubic":
        steps = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    elif shape == "long":
        steps = [[2, 0], [0, 1], [1, 0]]
    elif shape == "shift":
        steps = [[2, 1], [-1, 2]]
    for i, step in enumerate(steps):
        m.add_exchange(a, a, step, j if shape != "rect" or i == 0 else 2)
    return m


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("shape,p", [("square", 9), ("tri", 6), ("long", 6), ("shift", 7),
                                      ("rect", 7), ("cubic", 6)])
def test_infinite_lattices(shape, p, mode):
    r = compare(lattice(shape), p, mode, {"m": glc.spin(Z)})
    assert r["classical"]["bipartite"] == (shape not in {"tri", "long"})
    assert r["classical"]["placement"] == ("weighted" if shape == "rect" else "walks")
    if shape in {"square", "shift"}:
        assert r.susceptibility("m").coefficients[3] == 12


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("field", [0, 0.25, -0.5])
@pytest.mark.parametrize("degree", [2, 4, 6])
def test_field_and_derivatives(mode, field, degree):
    model = lattice("square", field=F(field) if mode == "rational" else field)
    compare(model, 7, mode, {"m": glc.spin(Z)}, field_order=degree)


@pytest.mark.parametrize("mode", modes)
def test_constants_odd_onsite_moments_and_distinct_local_axes(mode):
    m = glc.model(field=[1, 0, -2], mu_b=2)
    a = m.add_spin(sign(axis=[3, 4, 0]), onsite=2*x*x + y**5, g=[[1,0,0],[1,1,0],[0,0,1]])
    b = m.add_spin(sign(), onsite=z*z-3*z, field=[0, 0, 1])
    term = m.add_exchange(a, b, [0], [[0,0,1], [0,0,-1], [2,1,0]])
    m.add_exchange(b, a, [1], [[2,1,0],[1,2,0],[1,0,0]])
    for op in [glc.moment([1, 0, 1]), glc.onsite([x**3+2*y*y,z**6]), glc.bond_energy(term)]:
        compare(m, 6, mode, {"Q": op}, field_order=4)


@pytest.mark.parametrize("mode", modes)
def test_source_only_edges_and_odd_cycles(mode):
    m = glc.model()
    a, b, c = (m.add_spin(sign()) for _ in range(3))
    m.add_exchange(a, b, [0], -1)
    m.add_exchange(b, c, [0], 2)
    term = m.add_exchange(c, a, [0], 0)
    r = compare(m, 8, mode, {"b": glc.bond_operator(term.bond.reversed(), 1)}, direct=True)
    assert not r["classical"]["bipartite"]
    assert r.expectation("b").coefficients[2] == pytest.approx(-2/3)


@pytest.mark.parametrize("mode", modes)
def test_isolated_and_inequivalent_vertices_with_same_onsite(mode):
    m = glc.model(field=[0, 0, 1])
    a, b, c, _ = (m.add_spin(sign()) for _ in range(4))
    compare(m, 10, mode, {"m": glc.spin(Z)}, field_order=6)
    m.add_exchange(a, b, [0], -1)
    m.add_exchange(b, c, [0], -1)
    compare(m, 8, mode, {"m": glc.spin(Z)}, direct=True)


@pytest.mark.parametrize("mode", [m for m in modes if m != "rational"])
def test_selected_sources_and_mixed_responses(mode):
    m = glc.model(field=[0,0,0.25])
    a, b = m.add_spin(sign()), m.add_spin(sign())
    t = m.add_exchange(a, b, [0], 2)
    m.add_exchange(b, a, [1], -1)
    probes = dict(s=glc.spin(Z, weights=[1,-1]), b=glc.bond_energy(t),
                  c=glc.onsite([2*z*z,3*z+1]), u=glc.spin(Z))
    full = compare(m, 7, mode, probes)
    c = blocks(m, order=7, arithmetic=mode)
    c.add_expectation(probes)
    c.add_susceptibility("s", "b")
    r = c.run()
    for name in probes:
        assert full.expectation(name).coefficients == r.expectation(name).coefficients
    assert full.susceptibility("s", "b").coefficients == r.susceptibility("s", "b").coefficients


@pytest.mark.parametrize("seed", range(28))
def test_random_periodic(seed):
    rng = random.Random(seed)
    m = glc.model()
    number = F if glc.has_exact else lambda a, b: a / b
    spin = [m.add_spin(sign(), field=[0,0,number(rng.choice([0,-1,2]),4)],
                       onsite=rng.randint(-1,1)*z*z) for _ in range(3)]
    edges = []
    for i, j, d in [(0,1,0), (1,2,0), (2,0,1), (0,2,0), (1,1,1)]:
        edges.append(m.add_exchange(spin[i],spin[j],[d],number(rng.choice([-2,-1,0,1,2]),2)))
    probe = glc.spin(Z,weights=[1,2,-1]) if seed%2 else glc.bond_energy(rng.choice(edges))
    compare(m, 5+seed%2, "rational" if glc.has_exact else "floating", {"q":probe},
            field_order=2 if seed%3 else 4)


@exact
@pytest.mark.parametrize("seed", range(10))
def test_direct_trace_finite_graph(seed):
    # Independent rational sum over all spin assignments. No graph identities.
    rng = random.Random(seed)
    n, p = 5, 7
    m = glc.model()
    fields = [rng.randrange(-2, 3) for _ in range(n)]
    spins = [m.add_spin(sign(), field=[0,0,h]) for h in fields]
    links = [(i,j,rng.choice([-1,1])) for i in range(n) for j in range(i) if rng.random()<0.58]
    for i,j,v in links:
        m.add_exchange(spins[i],spins[j],[0],v)
    c = blocks(m, order=p, arithmetic="rational", field_order=6)
    c.add_observable("m",glc.spin(Z,weights=[1,-1,2,0,-1]))
    r = c.run()
    states = [(sum(h*s for h,s in zip(fields,row))-sum(v*row[i]*row[j] for i,j,v in links),
               row[0]-row[1]+2*row[2]-row[4]) for row in product([-1,1],repeat=n)]
    check_direct_sum(r, Counter(states), n, p)


@exact
def test_infinite_chain_in_field_through_15():
    # At p < circumference no connected diagram wraps around the ring.
    # Include all 65,536 assignments, aggregating by energy and moment.
    n, p = 16, 15
    m = glc.model(field=[0, 0, 2])
    a = m.add_spin(sign())
    m.add_exchange(a, a, [1], 1)
    calc = blocks(m, order=p, arithmetic="rational", field_order=6)
    calc.add_observable("m", glc.spin(Z))
    states = Counter()
    for bits in range(1 << n):
        mag = 2 * bits.bit_count() - n
        shift = (bits >> 1) | ((bits & 1) << (n-1))
        interaction = n - 2 * (bits ^ shift).bit_count()
        states[2*mag - interaction, mag] += 1
    check_direct_sum(calc.run(threads=threads), states, n, p)


def check_direct_sum(r, states, n, p):
    # log Z = log(1 + [Z/2^n - 1]), using the bivariate log recurrence.
    partition, log = {}, {}
    for i in range(p+1):
        for k in range(min(i,6)+1):
            partition[i,k] = F(sum(w*e**(i-k)*q**k for (e,q),w in states.items()),
                                (1<<n)*math.factorial(k)*math.factorial(i-k))
            if i:
                log[i,k] = partition[i,k] - sum(
                    F(j,i)*log[j,l]*partition.get((i-j,k-l),0)
                    for j in range(1,i) for l in range(min(j,k)+1))
    assert r.log_partition().coefficients == tuple(log.get((i,0),0)/F(n) for i in range(p+1))
    for k in range(1,7):
        assert r.field_derivative("m",k).coefficients == tuple(
            F(math.factorial(k),n)*log.get((i,k),0) for i in range(p+1))


@exact
@pytest.mark.parametrize("p", range(2, 9))
def test_repeated_line_block_crosses_half_order(p):
    # log Z per spin = log 2 + log(cosh(beta * (1+t))) / 2. At p=3
    # the two-line block is unique. At p=4 it can also occur twice.
    # From p=6 the four-line block can carry a two-line attachment.
    m = glc.model()
    a, b = m.add_spin(sign()), m.add_spin(sign())
    link = m.add_exchange(a, b, [0], -1)
    calc = blocks(m, order=p, arithmetic="rational")
    calc.add_observable("q", glc.bond_operator(link.bond, 1))
    r = calc.run()
    log = (0, 0, F(1, 4), 0, F(-1, 24), 0, F(1, 90), 0, F(-17, 5040))[:p+1]
    assert r.log_partition().coefficients == log
    for d in (1, 2):
        expected = tuple(math.perm(i, d)*c for i, c in enumerate(log))
        assert r.field_derivative("q", d).coefficients == expected
    # Only even multiplicities survive in the scalar pressure at zero field.
    assert r["classical"]["streamed_block_terms"] >= p//2 - p//4


@exact
def test_square_exact_through_16():
    # Butera and Comi, hep-lat/0204007 section IV, J=1 in their convention.
    c = blocks(lattice("square"), order=16, arithmetic="rational")
    c.add_observable("m", glc.spin(Z))
    r = c.run(threads=threads)
    assert r["cluster_count"] == 894
    assert r.heat_capacity().coefficients[-1] == F(263791524914,8513505)
    assert r.susceptibility("m").coefficients[-1] == F(10844734860976,14189175)
    assert r.to_dict()["series"] == c.run(threads=1).to_dict()["series"]


@pytest.mark.parametrize("mode", modes)
def test_replay_and_cli(mode, tmp_path):
    m = lattice("square")
    calc = blocks(m, order=6, arithmetic=mode, symmetry=glc.has_spglib)
    calc.add_observable("m",glc.spin(Z))
    assert "renormalized_scalar" in calc.describe()
    r = calc.run()
    path = tmp_path/"test.json"
    r.save(path)
    assert type(r).load(path).to_dict()["series"] == r.to_dict()["series"]
    assert glc.run(calc.request()).to_dict()["series"] == r.to_dict()["series"]
    if "GLC_TEST_BINARY" in os.environ:
        path.write_text(json.dumps(r.to_dict()["input"]))
        other = json.loads(subprocess.check_output([os.environ["GLC_TEST_BINARY"],"run",path]))
        assert other["algorithm"] == "renormalized"
        assert other["series"] == r.to_dict()["series"]


def test_restrictions_and_budgets():
    m = glc.model()
    m.add_spin(0.5)
    with pytest.raises(ValueError, match="unknown expansion algorithm"):
        blocks(m, order=4)
    with pytest.raises(ValueError, match="classical"):
        glc.experimental.renormalized_high_temperature(m, order=4)
    m = lattice("square")
    calc = blocks(m, order=5)
    calc.add_static_structure_factor({"m":glc.spin(Z)},momenta=[[0,0]])
    with pytest.raises((RuntimeError,ValueError), match="static_structure"):
        calc.run()
    for key in ("max_clusters","max_local_workspace_bytes","max_support_workspace_bytes"):
        with pytest.raises((RuntimeError,ValueError),match="budget|limit|max_clusters|workspace"):
            blocks(m,order=8,limits={key:1}).run()
    assert blocks(m,order=8,limits={"max_clusters":7}).run()["cluster_count"]==7


@pytest.mark.parametrize("steps,dimension", [
    ([[1, 0], [0, 1]], 2),
    ([[2, 1], [-1, 2]], 2),
    ([[1, 0], [2, 0]], 1),  # dependent directions
    ([[1, 0], [0, 1], [1, -1]], 1),
    ([[1, 0], [0, 1], [1, -1], [1, 1]], 1),
    ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 1),
    ([[1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]], 3),
    ([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], 3),
    ([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 2]], 1),
])
def test_free_walk_product_requires_independent_steps(steps, dimension):
    d = len(steps[0])
    cell = glc.unit_cell(*[[int(i == k) for i in range(d)] for k in range(d)])
    a = cell.add_site([0]*d)
    m = glc.model(cell, spin=sign())
    for step in steps:
        m.add_exchange(a, a, step, -1)
    r = compare(m, 6, "rational" if glc.has_exact else "floating", {"m": glc.spin(Z)})
    assert r["classical"]["walk_product_dimension"] == dimension


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("p", [2, 3, 5, 7, 8, 9])
def test_pressure_without_sources(mode, p):
    r = compare(lattice("square", field=1), p, mode)
    if p % 2:
        assert r["classical"]["blocks_by_size"][-1] == 0


@pytest.mark.parametrize("mode", modes)
def test_parallel_prefix_and_precision(mode):
    def solve(p, workers):
        c = blocks(lattice("square"), order=p, arithmetic=mode)
        c.add_observable("m", glc.spin(Z))
        return c.run(threads=workers)

    even = solve(16, 1)
    odd = solve(17, threads)
    assert even["cluster_count"] == odd["cluster_count"] == 894
    assert even["classical"]["blocks_by_size"] == odd["classical"]["blocks_by_size"][:-1]
    for name in even.series_names:
        expected = even.series(name).coefficients
        assert odd.series(name).coefficients[:len(expected)] == expected
    assert float(odd.heat_capacity().coefficients[16]) == float(F(263791524914, 8513505))
    assert float(odd.susceptibility("m").coefficients[-1]) == float(F(8130987171952, 4465125))


@exact
def test_same_lattice_one_or_two_sites_per_cell():
    # Independent root variables even when both sites have the same environment.
    c = glc.unit_cell([2, 0], [0, 1])
    a, b = c.add_site([0, 0]), c.add_site([0.5, 0])
    m = glc.model(c, spin=sign(), field=[0, 0, 1])
    m.add_exchange(a, b, [0, 0], -1)
    m.add_exchange(b, a, [1, 0], -1)
    for i in (a, b):
        m.add_exchange(i, i, [0, 1], -1)
    results = []
    for model in (lattice("square", field=1), m):
        calc = blocks(model, order=8, arithmetic="rational", field_order=4)
        calc.add_observable("m", glc.spin(Z))
        results.append(calc.run())
    assert [r["classical"]["placement"] for r in results] == ["walks", "weighted"]
    for name in results[0].series_names:
        if name.endswith("_per_site"):
            assert results[0].series(name).coefficients == results[1].series(name).coefficients


def test_parallel_generation_failure_is_recoverable():
    with pytest.raises((ValueError, RuntimeError), match="max_clusters"):
        blocks(lattice("square"), order=16, limits={"max_clusters": 700}).run(threads=threads)
    assert blocks(lattice("square"), order=4).run(threads=threads)["cluster_count"] == 2
