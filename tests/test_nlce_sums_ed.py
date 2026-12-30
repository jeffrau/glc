"""Independent open-chain checks of equilibrium time and static Kubo sums."""
import itertools

import pytest
import glc

ed = pytest.importorskip("glc_ed")
np = pytest.importorskip("numpy")
from glc_ed.bridge import from_glc


@pytest.fixture(scope="module", params=["dense", "split"])
def chain(request):
    if request.param == "dense":
        model = glc.model(field=[.17, -.29, .42])
        s = model.add_spin(.5)
        model.add_exchange(s, s, [1], [[.9, .23, .1], [-.12, .8, .17], [.3, -.07, .4]])
        dim, order = 2, 4
    else:
        # Exactly equal levels coexist with a resolvable tiny gap. Both
        # types of transition have weight, including across spin sectors.
        model = glc.model()
        s = model.add_spin(1, onsite=np.diag([0., 0., 2.**-28]).tolist())
        model.add_exchange(s, s, [1], np.diag([0., 0., .75]).tolist())
        dim, order = 3, 3

    rng = np.random.default_rng(297)
    ops = {k: (rng.normal(size=(dim, dim)) + 1j*rng.normal(size=(dim, dim)))/4
           for k in ("a", "b")}
    lattice = from_glc(model)
    patches = []
    for n in range(1, order+1):
        finite = ed.system(lattice.finite_cluster([n], periodic=False))
        sums = {k: sum(finite.embed({i: op}) for i in range(n)) for k, op in ops.items()}
        patches.append((finite.h, sums))
    return model, ops, patches


def check_prefixes(curve, extensive):
    # An open chain contains n-k+1 copies of the k-site chain. The first
    # difference is the NLCE partial sum, the second is the increment.
    assert curve.orders == tuple(range(1, len(extensive)+1))
    partial = np.diff(extensive, axis=0, prepend=0.)
    increments = np.diff(partial, axis=0, prepend=0.)
    np.testing.assert_allclose(curve.values, partial, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(curve.increments, increments, rtol=2e-12, atol=2e-12)


def time_reference(h, ops, beta, times):
    # Evolve the centred matrices in the physical basis. In particular
    # the adjoint belongs to the first member of each ordered pair.
    e, u = np.linalg.eigh(h)
    w = np.exp(-beta*(e-e[0]))
    rho = (u*(w/w.sum())) @ u.conj().T
    centred = {k: op - np.trace(rho @ op)*np.eye(len(h)) for k, op in ops.items()}
    traces = {pair: [] for pair in itertools.product(ops, repeat=2)}
    for t in times:
        evolution = (u*np.exp(-1j*t*e)) @ u.conj().T
        for a, op in centred.items():
            left = rho @ evolution.conj().T @ op.conj().T @ evolution
            for b, other in centred.items():
                traces[a, b].append(np.trace(left @ other))
    return traces


@pytest.mark.parametrize("method", ["direct", "moments", "recurrence", "auto"])
def test_ordered_time_sums(chain, method):
    model, ops, patches = chain
    beta = .83
    times = [i/64 for i in range(-48, 81)]
    pairs = list(itertools.product(ops, repeat=2))
    c = glc.nlce(model, order=len(patches), betas=beta, symmetry=False,
                 limits={"nlce_time_sum": method})
    c.add_time_correlations({k: glc.onsite([op.tolist()]) for k, op in ops.items()},
                            times=times, pairs=pairs)
    result = c.run(threads=1)
    expected = [time_reference(h, sums, beta, times) for h, sums in patches]
    for pair in pairs:
        curve = result.time_correlation(*pair)
        assert curve.times == tuple(times)
        check_prefixes(curve, [data[pair] for data in expected])


def hermitian(ops):
    return {k: (a+a.conj().T)/2 for k, a in ops.items()}


@pytest.mark.parametrize("method", ["direct", "regrouped", "auto"])
def test_static_kubo_sums(chain, method):
    model, ops, patches = chain
    betas = [.75, 0., 1e-8, 12.] + [i/8 for i in range(1, 33)]
    c = glc.nlce(model, order=len(patches), betas=betas, symmetry=False,
                 limits={"nlce_kubo_sum": method})
    c.add_observable({k: glc.onsite([op.tolist()]) for k, op in hermitian(ops).items()})
    result = c.run(threads=1)
    expected = []
    for h, sums in patches:
        probes = hermitian(sums)
        expected.append([ed.thermal(h, beta, operators=probes) for beta in betas])
    for a, b in itertools.combinations_with_replacement(ops, 2):
        curve = result.susceptibility(a, b)
        assert curve.betas == tuple(betas)
        check_prefixes(curve, [[data["susceptibility", a, b] for data in row]
                               for row in expected])
