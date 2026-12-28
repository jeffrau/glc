"""Thermal block spectra, transport, and unprojected measurement checks."""
import itertools
import math
import random

import pytest

import glc


def compare(a, b):
    for rows, refs in zip(a["increments"], b["increments"], strict=True):
        for x, y in zip(rows, refs, strict=True):
            for k in (x.keys() | y.keys()) - {"values"}:
                assert x[k] == y[k]
            for v, w in zip(x["values"], y["values"], strict=True):
                assert complex(*v) == pytest.approx(complex(*w), rel=2e-13, abs=2e-13)


def cell(m, *, arithmetic=None, **flags):
    return glc.nlce(m, expansion=glc.cells(), order=1, betas=[0., .31, 3.4, .31, 71.],
                    arithmetic=arithmetic,
                    limits=dict(nlce_sector_streaming=True, nlce_plan_sectors=True) | flags)


def check(calc):
    predicted = calc.plan().orders[-1]
    result = calc.run(threads=1)
    row = result["plan"]["orders"][-1]
    assert predicted["sector_dimensions"] == row["sector_dimensions"] == row["dense_blocks"]
    assert predicted["workspace_bound_bytes"] == row["workspace_bound_bytes"]
    assert sum(p["dimension"]*p["count"] for p in row["dense_blocks"]) + \
        row["reused_states"] == row["largest_dimension"]
    return result, row


def clique(n, d=2, field=(.13, .27, .19), exchange=None):
    m = glc.model(field=list(field))
    vertices = [m.add_spin((d-1)/2, [i/n]) for i in range(n)]
    for a, b in itertools.combinations(vertices, 2):
        m.add_exchange(a, b, [0], exchange or [[.3, 0, 0], [0, -.1, 0], [0, 0, .24]])
    return m, vertices


@pytest.mark.parametrize("n,d,blocks", [
    (3, 2, {4: 1, 2: 2}),
    (4, 2, {5: 1, 3: 3, 1: 2}),
    (5, 2, {6: 1, 4: 4, 2: 5}),
    (6, 2, {7: 1, 5: 5, 3: 9, 1: 5}),
    (3, 3, {10: 1, 8: 2, 1: 1}),
    (4, 3, {15: 4, 6: 2, 3: 3}),
    (3, 4, {20: 3, 4: 1}),
])
def test_tableau_dimensions(n, d, blocks):
    # Multiplicities from the hook-length and hook-content formulas.
    m, sites = clique(n, d)
    def run(**flags):
        c = cell(m, **flags)
        c.add_expectation("edge", glc.bond_operator(m.cell.bond(*sites[:2], [0]), .6))
        c.add_static_structure_factor({"x": glc.spin("x", site=sites[1]),
                                       "y": glc.spin("y", site=sites[1]),
                                       "z": glc.spin("z", weights=list(range(n)))})
        return c
    result, row = check(run())
    assert row["max_permutation_sites"] == n
    assert {p["dimension"]: p["count"] for p in row["dense_blocks"]} == blocks
    compare(result, run(sector_blocks=False).run())
    compare(result, run(nlce_sector_streaming=False).run())


@pytest.mark.parametrize("columns", [0, 1, 7, 99])
@pytest.mark.parametrize("n", [3, 4, 5, 6])
@pytest.mark.parametrize("isotropic", [False, True])
def test_reversal_degeneracies_and_broken_probe_symmetry(columns, n, isotropic):
    m, sites = clique(n, field=[0]*3, exchange=1. if isotropic else None)
    def run(**flags):
        c = cell(m, **flags)
        c.add_expectation("local", glc.spin([.31, .57, .42], site=sites[-1]))
        c.add_static_structure_factor({"a": glc.spin("y", site=sites[0]),
                                       "b": glc.spin("y", site=sites[-1]),
                                       "c": glc.spin("x"), "d": glc.spin("z")})
        return c
    val, row = check(run(**(dict(nlce_batch_columns=columns) if columns else {})))
    assert row["permutation_solves"] == 1
    if n % 2 or isotropic:
        assert row["reused_states"] > 0
    compare(val, run(nlce_pair_sectors=False, thermal_real_arithmetic=False).run())
    compare(val, run(nlce_sector_streaming=False).run())
    if columns == 0:
        other, info = check(run(nlce_permutations=False))
        assert info["permutation_solves"] == 0
        compare(val, other)
        compare(val, run(sector_blocks=False).run())


@pytest.mark.parametrize("seed", range(10))
def test_oriented_complex_bonds_and_swapped_families(seed):
    rng = random.Random(seed)
    # Two interchangeable triples, with a reflection exchanging entire
    # triples only for even seeds. Vary site order independently.
    order = list(range(6))
    rng.shuffle(order)
    m = glc.model(field=[.11, -.04, .03])
    sites = {i: m.add_spin(.5, [i/6]) for i in order}
    t = [[rng.uniform(-1, 1) for _ in range(3)] for i in range(3)]
    if seed % 2 == 0:
        t = [[(t[i][j]+t[j][i])/2 for j in range(3)] for i in range(3)]
    for i, j in itertools.product(range(3), range(3, 6)):
        if rng.randrange(2):
            m.add_exchange(sites[j], sites[i], [0], list(map(list, zip(*t))))
        else:
            m.add_exchange(sites[i], sites[j], [0], t)
    def run(**limits):
        c = cell(m, **limits)
        c.add_expectation("v", glc.spin([-.8, -.4, .1], site=sites[3]))
        c.add_static_structure_factor({
            "x": glc.spin("x", site=sites[0]), "y": glc.spin("y", site=sites[0]),
            "j": glc.bond_operator(m.cell.bond(sites[0], sites[4], [0]),
                                   [[0, 1, .5], [-.6, 0, 0], [0, .8, 0]])})
        return c
    val, row = check(run())
    assert row["max_permutation_sites"] == 3
    assert row["largest_sector"] == (16 if seed % 2 else 10)
    assert row["density_solves"] == 1
    compare(val, run(nlce_batch_columns=3).run())
    compare(val, run(sector_blocks=False).run())
    compare(val, run(nlce_sector_streaming=False).run())


@pytest.mark.parametrize("seed", [9, 23, 41, 113])
@pytest.mark.parametrize("arithmetic", [None, "double"])
def test_three_level_locals_nonsymmetric_probes_and_independent_trace(seed, arithmetic):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(seed)
    def random_matrix():
        return (rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)))/4
    def hermitian():
        v = random_matrix()
        return v + v.conj().T
    u, v, h, t = random_matrix(), random_matrix(), hermitian(), hermitian()
    m = glc.model()
    sites = [m.add_local(h.tolist(), {k: x.tolist() for k, x in zip("uvt", [u, v, t])},
                         position=[i/3]) for i in range(3)]
    for i, j in itertools.combinations(sites, 2):
        m.add_product(i, "t", j, "t", [0], coefficient=.25)
    def run(**limits):
        c = cell(m, arithmetic=arithmetic, **limits)
        c.add_static_structure_factor({"a": glc.operator(sites[0], "u"),
                                       "b": glc.operator(sites[1], "v")})
        return c
    val, row = check(run())
    assert row["max_permutation_sites"] == 3 and row["density_solves"] == 1
    compare(val, run(nlce_batch_columns=1).run())
    compare(val, run(nlce_sector_streaming=False).run())
    def embed(mat, i):
        return np.kron(np.eye(3**i), np.kron(mat, np.eye(3**(2-i))))
    H = sum(embed(h, i) for i in range(3)) + .25*sum(
        embed(t, i) @ embed(t, j) for i, j in itertools.combinations(range(3), 2))
    e, V = np.linalg.eigh(H)
    a, b = embed(u, 0), embed(v, 1)
    for k, beta in enumerate(val.betas):
        p = np.exp(-beta*(e-e.min()))
        rho = (V*(p/p.sum())) @ V.conj().T
        target = np.trace(rho @ a.conj().T @ b) - np.trace(rho @ a).conjugate()*np.trace(rho @ b)
        assert val.covariance("a", "b", per="cell").at_order(1)[k] == pytest.approx(
            target, abs=2e-13, rel=2e-13)


@pytest.mark.parametrize("mode", ["none", "label", "mixed", "kubo", "time"])
def test_label_only_and_transition_rules(mode):
    m, sites = clique(5, field=[0]*3, exchange=.78)
    def run(**flags):
        c = cell(m, **flags)
        if mode == "time":
            c = glc.nlce(m, order=1, expansion=glc.cells(), betas=.3, limits=flags)
            c.add_time_correlations({"x": glc.spin("x", site=sites[1])}, times=[-.4, 0., .8])
        elif mode == "kubo":
            c.add_observable("x", glc.spin("x", site=sites[1]))
        elif mode == "label":
            c.add_observable("z", glc.spin("z"))
        elif mode == "mixed":
            c.add_expectation({"z": glc.spin("z"), "q": glc.spin("z", site=sites[-1])})
            c.add_susceptibility("q", "z")
        return c
    r = run(nlce_sector_streaming=True).run()
    row = r["plan"]["orders"][-1]
    if mode in ("time", "kubo"):
        assert "sector_streams" not in row
    else:
        assert row["sector_streams"] == 1
    if mode in ("label", "mixed"):
        assert row["label_responses"] == 1
    compare(r, run(sector_blocks=False).run())
    compare(r, run(nlce_sector_streaming=False).run())


def test_tiny_asymmetry_is_not_rounded_to_symmetry():
    # A formally nonzero antisymmetric exchange forbids the swap even
    # though it is smaller than the relative accuracy of the diagonal.
    m = glc.model(field=[.2, .3, -.1])
    a, b = m.add_spin(.5), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], [[1, 1e-26, 0], [-1e-26, 1, 0], [0, 0, .7]])
    result, row = check(cell(m))
    assert row["permutation_solves"] == 0
    assert row["largest_sector"] == 4
    compare(result, cell(m, sector_blocks=False).run())


@pytest.mark.parametrize("scheme", ["sites", "bonds"])
@pytest.mark.parametrize("symmetry", [False, True])
def test_embeddings_and_linked_subtraction(scheme, symmetry):
    square = glc.unit_cell([1, 0], [0, 1])
    square.add_site([0, 0])
    m = glc.model(square, spin=.5, field=[.17, 0., .25])
    m.add_exchange(glc.neighbours(square), [[.4, 0, 0], [0, .4, 0], [0, 0, .7]])
    def calculate(**flags):
        c = glc.nlce(m, order=4, expansion=getattr(glc, scheme)(), betas=[0., .5, 8.],
                     symmetry=symmetry, limits=flags)
        c.add_static_structure_factor({"x": glc.spin("x"), "y": glc.spin("y")})
        return c.run()
    r = calculate(nlce_sector_streaming=True)
    assert r["plan"]["orders"][-1]["max_permutation_sites"] >= 3
    compare(r, calculate(nlce_sector_streaming=False))
    compare(r, calculate(sector_blocks=False, nlce_graphs=False))


def test_automatic_admission_and_large_interchangeable_set():
    # Nine qubits exceed the local projector table size. A subgroup still
    # gives a complete thermal trace with significantly smaller blocks.
    m, sites = clique(9, field=[.1, 0., .21])
    def run(**flags):
        c = glc.nlce(m, expansion=glc.cells(), order=1, betas=[0., .12, 1.2], limits=flags)
        c.add_static_structure_factor({"x": glc.spin("x", site=sites[0]),
                                       "y": glc.spin("y", site=sites[-1])})
        return c
    plain = run().plan().orders[-1]
    pred = run(nlce_plan_sectors=True).plan().orders[-1]
    budget = pred["workspace_bound_bytes"]
    assert budget < plain["workspace_bound_bytes"]
    assert pred["max_permutation_sites"] == 8
    result = run(max_local_workspace_bytes=budget).run()
    row = result["plan"]["orders"][-1]
    assert row["sector_dimensions"] == pred["sector_dimensions"] == row["dense_blocks"]
    assert row["workspace_bound_bytes"] <= budget
    compare(result, run(nlce_sector_streaming=False).run())
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        run(max_local_workspace_bytes=budget, nlce_sector_streaming=False).run()
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        run(max_local_workspace_bytes=1000).run()


@pytest.mark.parametrize("d", [2, 3, 4])
@pytest.mark.parametrize("groups", [True, False])
def test_mixed_leaf_group_with_other_local_dimension(d, groups):
    m = glc.model(field=[0., 0., .1])
    root = m.add_spin(.5 if d != 2 else 1)
    leaves = [m.add_spin((d-1)/2, [.2*i]) for i in range(1, 4)]
    for leaf in leaves:
        m.add_exchange(root, leaf, [0], [[.4, .21, 0], [-.21, .4, 0], [0, 0, -.3]])
    def run(**flags):
        c = cell(m, **flags)
        c.add_expectation({"z": glc.spin("z"), "x": glc.spin("x", site=root)})
        c.add_static_structure_factor({"i": glc.spin("x", site=leaves[1]),
                                       "j": glc.spin("y", site=leaves[-1])})
        return c
    r, row = check(run(nlce_permutations=groups))
    assert row["max_permutation_sites"] == (3 if groups else 0)
    compare(r, run(sector_blocks=False).run())
    compare(r, run(nlce_sector_streaming=False).run())


@pytest.mark.parametrize("d", [2, 3])
def test_streamed_scalar_mixed_response(d):
    # Force both the density and the column path with a conserved number,
    # a nonconserved partner, off-sector transitions and a large beta.
    m, sites = clique(4, d, field=[0, 0, .13], exchange=.7)
    def run(**flags):
        c = cell(m, **flags)
        c.add_expectation({"N": glc.spin("z"), "M": glc.spin("z", site=sites[-1])})
        c.add_susceptibility("N", "M")
        c.add_static_structure_factor({"x": glc.spin("x"), "y": glc.spin("y")})
        return c
    result, row = check(run())
    assert row["label_responses"] == 1
    compare(result, run(nlce_batch_columns=1).run())
    compare(result, run(sector_blocks=False).run())
    compare(result, run(nlce_sector_streaming=False).run())


@pytest.mark.parametrize("seed", range(12))
def test_nonqubit_reversal_with_degenerate_multiplets(seed):
    # A reversal-fixed multiset of three different local levels occurs
    # in two independent rows of the same permutation representation.
    rng = random.Random(seed)
    t = [rng.uniform(-.9, .9) for _ in range(3)]
    yz = rng.uniform(-.2, .2) if seed % 2 else 0.
    m, sites = clique(3, d=3, field=[0., 0., 0.],
                       exchange=[[t[0], 0, 0], [0, t[1], yz], [0, yz, t[2]]])
    def run(**flags):
        c = cell(m, **flags)
        c.add_static_structure_factor({
            "probe": glc.spin([.4, 1, .6], site=sites[0]),
            "other": glc.spin("z", weights=[.5, -1., 0.])})
        return c
    r, row = check(run())
    assert row["max_permutation_sites"] == 3
    compare(r, run(nlce_batch_columns=2).run())
    compare(r, run(sector_blocks=False).run())
    compare(r, run(nlce_sector_streaming=False).run())


def test_thermal_trace_rescales_across_components_and_repeated_betas():
    m = glc.model()
    op = [[0, 1, 1j], [1, 0, 0], [0, -2, 0]]
    h = [[101, .5j, 0], [-.5j, 100, 0], [0, 0, -30]]
    u = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    sites = [m.add_local(h, {"v": op, "u": u}, position=[i/3]) for i in range(3)]
    for a, b in itertools.combinations(sites, 2):
        m.add_product(a, "u", b, "u", [0], coefficient=.3)
    def run(**flags):
        c = glc.nlce(m, order=1, expansion=glc.cells(), betas=[1000., .0003, 0., 1000.],
                     limits=flags)
        c.add_static_structure_factor({"a": glc.operator(sites[0], "v"),
                                       "b": glc.operator(sites[1], "v")})
        return c.run()
    a = run(nlce_sector_streaming=True)
    assert a["plan"]["orders"][-1]["sector_streams"] == 1
    compare(a, run(nlce_sector_streaming=True, nlce_batch_columns=1))
    compare(a, run(sector_blocks=False))
    compare(a, run(nlce_sector_streaming=False))


@pytest.mark.parametrize("field", [[0, 0, 0], [.11, 0, .23], [.12, .29, -.13]])
@pytest.mark.parametrize("backend", ["spin", "local"])
@pytest.mark.parametrize("path", ["density", "batch", "component", "full"])
def test_double_ordered_pairs_and_embeddings(field, backend, path):
    m, sites = clique(5, field=field)
    # Leave a triple of interchangeable sites. A fully symmetric clique
    # splits into blocks too small for the adjoint of the bond insertion
    # to fit inside one matrix workspace, so it would choose columns.
    m.set_onsite(sites[3], [[0, .045], [.045, 0]])
    m.set_onsite(sites[4], [[.05, 0], [0, -.05]])
    limits = dict(nlce_plan_sectors=True, nlce_sector_streaming=path in ("density", "batch"))
    if path == "batch":
        limits["nlce_batch_columns"] = 2
    if path == "full":
        limits["sector_blocks"] = False
    def run(**options):
        c = glc.nlce(m, expansion=glc.cells(), order=1, betas=[.3, 0, 3.1, .3],
                     backend=backend, **options)
        c.add_expectation({"m": glc.spin("x", site=sites[0])})
        c.add_static_structure_factor({"x": glc.spin("x", site=sites[0]),
                                       "y": glc.spin("y", site=sites[0]),
                                       "b": glc.bond_operator(m.cell.bond(*sites[1:3], [0]), .4)})
        return c
    calc = run(arithmetic="double", limits=limits)
    val = calc.run(threads=1)
    row = val["plan"]["orders"][-1]
    assert val["precision_bits"] == 53 and val["arithmetic"] == "double"
    assert val["accumulation_precision_bits"] >= 53
    assert calc.request()["expansion"]["arithmetic"] == "double"
    if path in ("density", "batch"):
        assert row["sector_dimensions"] == calc.plan().orders[-1]["sector_dimensions"]
        assert row.get("density_solves", 0) == int(path == "density")
    compare(val, run(limits={"sector_blocks": False}).run(threads=1))


@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize("mode", ["spectrum", "labels", "kubo", "time", "ground", "response"])
def test_double_linked_orders_and_transition_basis(mode, real):
    m = glc.model(field=[0, 0, 2.])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], .71)
    options = dict(ground_state=True) if mode in ("ground", "response") else dict(betas=.82)
    c = glc.nlce(m, order=5, limits={"thermal_real_arithmetic": real},
                 solver="ed", **options)
    if mode == "labels":
        c.add_observable("z", glc.spin("z"))
    if mode in ("kubo", "response"):
        c.add_observable("x", glc.spin("x"))
    if mode == "ground":
        c.add_expectation("z", glc.spin("z"))
        c.add_static_structure_factor({"x": glc.spin("x"), "y": glc.spin("y")})
    if mode == "time":
        c.add_time_correlations({"x": glc.spin("x"), "y": glc.spin("y")},
                                pairs=[("x", "y"), ("y", "x")], times=[0, -.35, .21])
    ref = c.run(threads=1)
    result = glc.run(c.request(), arithmetic="double", threads=2)
    assert result["accumulation_precision_bits"] == ref["precision_bits"]
    compare(ref, result)


def test_double_plan_workspace_and_replay(tmp_path):
    import json
    m, _ = clique(5, field=[.17, 0., .24])
    def calc(arithmetic, **options):
        c = glc.nlce(m, order=1, expansion=glc.cells(), betas=.2, arithmetic=arithmetic,
                     limits=dict(nlce_sector_streaming=True, nlce_plan_sectors=True,
                                 nlce_permutations=False, **options))
        c.add_static_structure_factor({"x": glc.spin("x"), "z": glc.spin("z")})
        return c
    small = calc("double")
    big = calc("floating")
    budget = small.plan().orders[-1]["workspace_bound_bytes"]
    other = big.plan().orders[-1]["workspace_bound_bytes"]
    out = calc("double", max_local_workspace_bytes=budget).run()
    assert out["plan"]["orders"][-1]["workspace_bound_bytes"] == budget <= other
    if out["accumulation_precision_bits"] > 53:
        assert budget < other
        with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
            calc("floating", max_local_workspace_bytes=budget).run()
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        calc("double", max_local_workspace_bytes=budget-1).run()
    path = tmp_path / "request.json"
    path.write_text(json.dumps(glc.native_input(small.request())))
    assert glc.run(path)["increments"] == out["increments"]
    out.save(path)
    assert glc.NLCEResult.load(path).to_dict() == out.to_dict()
    for invalid in ("rational", "quad", "float32", False):
        with pytest.raises(ValueError, match="arithmetic"):
            calc(invalid)
    req = small.request()
    req["expansion"]["arithmetic"] = "float32"
    with pytest.raises((ValueError, RuntimeError), match="arithmetic"):
        glc.run(req)
    with pytest.raises((ValueError, RuntimeError)):
        glc.run(glc.high_temperature(m, order=1).request(), arithmetic="double")


@pytest.mark.parametrize("arithmetic", ["floating", "double"])
@pytest.mark.parametrize("count", [2, 3])
def test_conserved_charge_admission_uses_projected_blocks(arithmetic, count):
    # Connected groups of four spins sharing a vertex. The 7-spin case is
    # below the normal streaming threshold, the 10-spin case above it.
    m = glc.model()
    sites = [m.add_spin(.5, [i / 16]) for i in range(3 * count + 1)]
    for start in range(0, 3 * count, 3):
        for a, b in itertools.combinations(sites[start:start+4], 2):
            m.add_exchange(a, b, [0], 1)

    def calc(**limits):
        c = glc.nlce(m, order=1, expansion=glc.cells(), arithmetic=arithmetic,
                     temperatures=[.6, 1.2, 2.5, 4.], limits=limits)
        c.add_observable("z", glc.spin("z"))
        return c

    planned = calc(nlce_plan_sectors=True).plan().orders[-1]
    budget = planned["workspace_bound_bytes"]
    size = max(block["dimension"] for block in planned["sector_dimensions"])
    assert size < math.comb(len(sites), len(sites) // 2)
    admitted = calc(max_local_workspace_bytes=budget).run(threads=1)
    row = admitted["plan"]["orders"][-1]
    assert row["label_responses"] == 1
    assert row["dense_blocks"] == planned["sector_dimensions"]
    assert row["workspace_bound_bytes"] == budget
    compare(admitted, calc(nlce_sector_streaming=False).run(threads=1))
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        calc(nlce_sector_streaming=False, max_local_workspace_bytes=budget).run(threads=1)
    with pytest.raises((ValueError, RuntimeError), match=f"largest projected block {size}"):
        calc(max_local_workspace_bytes=budget-1).run(threads=1)


def _dense_counts(r):
    rows = r["plan"]["orders"]
    return tuple(sum(item["count"] for row in rows for item in row[key])
                 for key in ("dense_blocks", "mkl_blocks"))


def test_dense_selector_and_availability():
    m, _ = clique(4, field=[.12, 0, .3])
    def make(solver):
        return glc.nlce(m, order=1, expansion=glc.cells(), betas=[0., 1.],
                        arithmetic="double", dense_solver=solver)

    with pytest.raises(ValueError, match="dense_solver"):
        make("other")
    req = make("auto").request()
    assert "dense_solver" not in req["expansion"]
    req["expansion"]["dense_solver"] = "other"
    with pytest.raises(ValueError, match="dense_solver"):
        glc.run(req)
    default = make("auto").run()
    assert default["plan"]["mkl_available"] == glc.has_nlce_mkl
    assert default["plan"]["dense_solver_request"] == "auto"
    dense, mkl = _dense_counts(default)
    assert dense and not mkl
    compare(default, make("eigen").run())
    if not glc.has_nlce_mkl:
        for call in (make("mkl").plan, make("mkl").run):
            with pytest.raises(ValueError, match="GLC_WITH_MKL"):
                call()
    else:
        forced = make("mkl").run()
        assert _dense_counts(forced) == (dense, dense)
        assert forced["plan"]["dense_solver_request"] == "mkl"
        compare(default, forced)


@pytest.mark.parametrize("mode", ["floating", "ground", "complex", "vectors", "forced_complex"])
def test_dense_solver_fallback_requires_eligible_blocks(mode):
    m, _ = clique(4, field=[.1, .27 if mode == "complex" else 0, 3])
    def make(solver):
        calc = glc.nlce(m, order=1, expansion=glc.cells(), solver="ed", dense_solver=solver,
                        arithmetic="floating" if mode == "floating" else "double",
                        limits={"thermal_real_arithmetic": mode != "forced_complex"},
                        **({"ground_state": True} if mode == "ground" else {"betas": [.1, .25]}))
        if mode == "vectors":
            calc.add_observable("x", glc.spin("x"))
        return calc
    auto = make("auto").run()
    assert _dense_counts(auto)[1] == 0
    compare(auto, make("eigen").run())
    if glc.has_nlce_mkl and mode in ("complex", "vectors", "forced_complex"):
        forced = make("mkl").run()
        compare(auto, forced)
        kernel = "dsyevd_V" if mode == "vectors" else "zheevd_N"
        assert forced["plan"]["orders"][0]["mkl_routines"] == {kernel: _dense_counts(forced)[0]}
        return
    for call in (make("mkl").plan, make("mkl").run):
        with pytest.raises(ValueError, match="dense_solver=mkl"):
            call()


@pytest.mark.parametrize("n", [9, 10])
def test_dense_auto_block_cutoff(n):
    # Keep a single block to straddle the automatic cutover at 1024.
    m = glc.model(field=[.21, 0., .37])
    sites = [m.add_spin(.5, [i/n]) for i in range(n)]
    for i in range(1, n):
        m.add_exchange(sites[i-1], sites[i], [0], .71 + .01*i)
    def run(solver):
        return glc.nlce(m, order=1, expansion=glc.cells(), arithmetic="double", betas=[0, .5, 2],
                        limits={"sector_blocks": False}, dense_solver=solver).run(threads=1)
    auto = run("auto")
    assert auto["plan"]["mkl_auto_dimension"] == 1024
    assert _dense_counts(auto) == (1, int(glc.has_nlce_mkl and n == 10))
    ref = run("eigen")
    assert _dense_counts(ref) == (1, 0)
    compare(auto, ref)


@pytest.mark.skipif(not glc.has_nlce_mkl, reason="optional oneMKL")
@pytest.mark.parametrize("stream", [True, False])
def test_mkl_dense_budget_and_replay(stream, tmp_path):
    m, _ = clique(6, field=[0, 0, 0], exchange=1.)
    def make(solver, **options):
        return glc.nlce(m, order=1, expansion=glc.cells(), arithmetic="double",
                        dense_solver=solver, betas=[0, .61, .61, 14.],
                        limits=dict(nlce_sector_streaming=stream, nlce_plan_sectors=stream,
                                    sector_blocks=stream, **options))
    c = make("mkl")
    budget = c.plan().orders[-1]["workspace_bound_bytes"]
    assert budget > make("eigen").plan().orders[-1]["workspace_bound_bytes"]
    r = make("mkl", max_local_workspace_bytes=budget).run()
    assert _dense_counts(r)[0] == _dense_counts(r)[1] > 0
    compare(r, make("eigen").run())
    with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
        make("mkl", max_local_workspace_bytes=budget-1).run()
    p = tmp_path / "dense.json"
    r.save(p)
    assert glc.NLCEResult.load(p).to_dict() == r.to_dict()
    compare(r, glc.run(c.request()))


@pytest.mark.skipif(not glc.has_nlce_mkl, reason="optional oneMKL")
@pytest.mark.parametrize("vectors", [True, False])
def test_mkl_cluster_workers_with_runtime_limit(vectors):
    import json
    import os
    import subprocess
    import sys

    square = glc.unit_cell([1, 0], [0, 1])
    square.add_site([0, 0])
    m = glc.model(square, spin=.5)
    m.add_exchange(glc.neighbours(square), .73)
    c = glc.nlce(m, order=5, arithmetic="double", dense_solver="mkl",
                 betas=[0., .27, .8], limits={"nlce_sector_streaming": True,
                                             "thermal_real_arithmetic": not vectors})
    if vectors:
        c.add_static_structure_factor({"x": glc.spin("x"), "y": glc.spin("y")})
    else:
        c.add_observable("z", glc.spin("z"))
    serial = c.run(threads=1)
    assert _dense_counts(serial)[0] == _dense_counts(serial)[1] > 0
    if glc.has_openmp:
        compare(serial, c.run(threads=3))
    # The runtime cap must take effect before the first OpenMP call.
    child = subprocess.run(
        [sys.executable, "-c", "import json,sys,glc; "
         "r=glc.run(json.load(sys.stdin),threads=3 if glc.has_openmp else 1); "
         "print(json.dumps(r.to_dict()))"],
        input=json.dumps(glc.native_input(c.request())), text=True,
        capture_output=True, timeout=30, check=True, env=dict(os.environ, OMP_THREAD_LIMIT="1"))
    result = json.loads(child.stdout)
    assert _dense_counts(result) == _dense_counts(serial)
    compare(serial, result)


@pytest.mark.skipif(not glc.has_nlce_mkl, reason="optional oneMKL")
@pytest.mark.parametrize("path", ["density", "batch", "full", "transition", "time"])
@pytest.mark.parametrize("real", [True, False])
def test_mkl_dense_vectors(path, real):
    m, sites = clique(5, field=[.1, 0 if real else .24, .29])
    m.set_onsite(sites[-1], [[0, .17], [.17, 0]])
    ops = {"u": glc.spin([.2, -.51, .7], site=sites[0]), "y": glc.spin("y", site=sites[1])}
    stream = path in ("density", "batch")

    def make(solver, **options):
        limits = dict(nlce_sector_streaming=stream, nlce_plan_sectors=stream,
                      sector_blocks=path != "full", **options)
        if path == "full":
            limits["nlce_batch_columns"] = 1  # Keep the byte boundary independent of batching.
        if path == "batch":
            limits["nlce_batch_columns"] = 2
        c = glc.nlce(m, order=1, expansion=glc.cells(), arithmetic="double",
                     betas=[.53] if path == "time" else [0., .32, .32, 2.],
                     dense_solver=solver, limits=limits)
        if path == "time":
            c.add_time_correlations(ops, times=[0, -.31, .31], pairs=[("y", "u"), ("u", "y")])
        else:
            c.add_static_structure_factor(ops)
            if path == "transition":
                c.add_observable(ops)
        return c

    plan = make("mkl").plan().orders[-1]
    budget = plan["workspace_bound_bytes"]
    r = make("mkl", max_local_workspace_bytes=budget).run()
    row = r["plan"]["orders"][0]
    assert row["mkl_blocks"] == row["dense_blocks"]
    assert row["mkl_routines"] == {("dsyevd_V" if real else "zheevd_V"): _dense_counts(r)[0]}
    compare(r, make("eigen").run())
    if path in ("full", "density"):
        with pytest.raises((ValueError, RuntimeError), match="max_local_workspace_bytes"):
            make("mkl", max_local_workspace_bytes=budget-1).run()


@pytest.mark.skipif(not glc.has_nlce_mkl, reason="optional oneMKL")
def test_mkl_complex_auto_vectors():
    m = glc.model(field=[.12, -.26, .71])
    a = [m.add_spin(.5, [i/10]) for i in range(10)]
    for i in range(9):
        m.add_exchange(a[i], a[i+1], [0], .17+.1*i)
    c = glc.nlce(m, order=1, expansion=glc.cells(), arithmetic="double",
                 limits={"sector_blocks": False}, betas=[0., .5])
    c.add_static_structure_factor({"x": glc.spin("x", site=a[0])})
    r = c.run()
    row = r["plan"]["orders"][0]
    if glc.nlce_cuda_available():
        assert row["cuda_routines"] == {"zheevd_V": 1}
    else:
        assert row["mkl_routines"] == {"zheevd_V": 1}
    assert r.variance("x", per="cell").values[0][0] == pytest.approx(.25, abs=1e-13)


@pytest.mark.parametrize("arithmetic", ["floating", "double"])
def test_unsplit_shared_density(arithmetic):
    # An asymmetric bond and a tilted field leave a single 64-state block.
    # Two assignments of the probes can still reuse a single Gibbs matrix.
    m = glc.model(field=[.24, -.15, .37])
    a, b = m.add_spin(.5), m.add_spin(.5, [.4])
    j = [[.5, .11, .07], [.15, .12, .06], [-.07, -.06, .24]]
    m.add_exchange(a, b, [0], j)
    m.add_exchange(b, a, [1], j)

    def run(grid, **limits):
        c = glc.nlce(m, order=6, betas=grid, arithmetic=arithmetic, symmetry=False,
                     limits=dict(nlce_plan_sectors=True, **limits))
        c.add_static_structure_factor({"x": glc.spin("x", weights=[1, .37]),
                                       "w": glc.spin([.51, -.23, .67], weights=[-.2, .93])})
        return c.run(threads=1)

    grid = [.25, .81]
    fast = run(grid)
    row = fast["plan"]["orders"][-1]
    assert row["solves"] == 1 and row["translated"] == 2
    assert row["largest_sector"] == 64
    assert row["density_solves"] == 1
    assert row["measurement_rank"] == 12 and row["measurement_inputs"] == 24
    for flags in ({"nlce_batch_columns": 3}, {"nlce_sector_streaming": False}):
        r = run(grid, **flags)
        assert not r["plan"]["orders"][-1].get("density_solves")
        compare(fast, r)
    # Enough local products now justify a Gibbs matrix even for one assignment.
    plain = run(grid, nlce_graphs=False)
    assert plain.plan.orders[-1]["density_solves"] == 2
    compare(fast, plain)
    assert run([0, *grid]).plan.orders[-1]["density_solves"] == 1
    assert not run([0, *grid, 1., 1.5]).plan.orders[-1].get("density_solves")


def test_unsplit_gibbs_cost_boundary():
    m = glc.model(field=[.12, .22, .78])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[.5, .11, .07], [.15, .12, .06], [-.07, -.06, .24]])

    def plan(points):
        c = glc.nlce(m, order=11, betas=[.1*i for i in range(points)], symmetry=False,
                     arithmetic="double", limits=dict(nlce_plan_sectors=True))
        c.add_static_structure_factor({s: glc.spin(s) for s in "xyz"})
        return {r["largest_dimension"]: r.get("density_solves", 0) for r in c.plan().orders}
    four, eight = plan(4), plan(8)
    assert four[512] == eight[512] == four[1024] == 1
    assert eight[1024] == four[2048] == 0
