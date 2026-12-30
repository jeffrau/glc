"""Small, forced routes. Parameter IDs are part of the release coverage report.

The independent ED ledger records the geometry, arithmetic, observable, actual
kernel, and minimum comparison order for the larger seeded grids.
"""
import math
from fractions import Fraction as F

import pytest
import glc


def require(mode):
    if mode == "quad" and not glc.has_quad:
        pytest.skip("optional quad build")
    if mode == "rational" and not glc.has_exact:
        pytest.skip("optional GMP build")


def arithmetic(r, mode):
    if mode == "quad":
        assert r["arithmetic_significand_bits"] == 113
    elif mode == "rational":
        assert isinstance(r.energy, glc.ExactSeries)
    else:
        assert r.get("arithmetic_significand_bits", 0) < 113
        assert not isinstance(r.energy, glc.ExactSeries)


@pytest.mark.parametrize("mode", ["floating", "rational", "quad"])
@pytest.mark.parametrize("d,kernel", [(1,"scalar_ising"), (2,"xy_currents"), (3,"sphere_moments"),
                                      (1,"renormalized_scalar"), (2,"renormalized_vector"),
                                      (3,"renormalized_vector")])
def test_classical_energy(d, kernel, mode):
    require(mode)
    m = glc.model()
    a = m.add_spin(glc.classical_ising() if d == 1 else glc.classical_spin(d))
    m.add_exchange(a, a, [1], 1)
    blocks = kernel.startswith("renormalized")
    # Force both ordinary and vertex kernels even when the default changes.
    algorithm = "renormalized" if blocks else "clusters"
    r = glc.high_temperature(m, order=4, arithmetic=mode, algorithm=algorithm).run()
    assert r["algorithm"] == algorithm
    if blocks:
        automatic = glc.high_temperature(m, order=4, arithmetic=mode).run()
        legacy = glc.experimental.renormalized_high_temperature(m, order=4, arithmetic=mode).run()
        assert automatic["algorithm"] == algorithm
        assert legacy["algorithm"] == "experimental_renormalized"
        for other in (automatic, legacy):
            assert other["classical"]["kernel"] == kernel
            arithmetic(other, mode)
            assert other["series"] == r["series"]
    assert r["classical"]["kernel"] == kernel
    arithmetic(r, mode)
    # Independent zero-field angular moments on a chain.
    ref = (0, -F(1, d), 0, F(1, d*d*(d+2)))
    if mode == "rational":
        assert r.energy.coefficients == ref
    else:
        assert r.energy.coefficients == pytest.approx(ref, abs=1e-14)


@pytest.mark.parametrize("algorithm", ["clusters", "sites", "rectangles"])
@pytest.mark.parametrize("mode", ["floating", "quad"])
def test_ising_energy(algorithm, mode):
    require(mode)
    m = glc.model(field=[1, 0, 0])
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[0,0,0], [0,0,0], [0,0,-2]])
    r = glc.ising(m, axes=[[0,0,1]], algorithm=algorithm, order=6, arithmetic=mode).run()
    arithmetic(r, mode)
    assert r["algorithm"] == algorithm
    # Fermion dispersion sqrt(1-2*x*cos(k)+x^2) gives squared binomial coefficients.
    assert r.energy.coefficients == pytest.approx([-.5,0,-1/8,0,-1/128,0,-1/512], abs=1e-14)


@pytest.mark.parametrize("algorithm", ["virtual", "clusters"])
def test_high_field_hopping(algorithm):
    m = glc.model(field=[0,0,2])
    a = m.add_spin(.5)
    m.add_exchange(a,a,[1],.5)
    c = glc.high_field(m, order=4, algorithm=algorithm)
    c.add_excitations()
    r = c.run()
    assert r["algorithm"] == algorithm
    for k in (0,.127,.5):
        e = r.branches([k])[0].energy
        assert e.coefficients == pytest.approx([2,.5*(math.cos(2*math.pi*k)-1),0,0,0],abs=2e-14)


@pytest.mark.parametrize("algorithm", ["clusters", "inverse_response"])
def test_local_product_gap_and_response(algorithm):
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5)
    m.add_exchange(a,b,[0],1)
    for i in (a,b):
        m.add_exchange(i,i,[1],1)
    c = glc.local_product(m, blocks=[[a,b]], order=4, algorithm=algorithm)
    fast = algorithm == "inverse_response"
    c.add_static_response(glc.spin("z",weights=[1,-1]), wavevector=[.5], gap=fast)
    if not fast:
        c.add_excitations()
    r = c.run()
    assert r["algorithm"] == algorithm
    gap = r.static_response().gap if fast else r.branches([.5])[0].energy
    assert gap.coefficients[:3] == pytest.approx([1,-1,.5])
    assert r.static_response(per="cell").susceptibility.coefficients[0] == pytest.approx(2)


def chain():
    m = glc.model(field=[.5,.4,2])
    a = m.add_spin(.5)
    m.add_exchange(a,a,[1],[[.6,.25,0],[-.23,.4,.1],[.03,-.33,.5]])
    return m


@pytest.mark.parametrize("solver", ["ed","auto","xdiag"])
def test_ground_nlce_energy(solver):
    if not glc.has_xdiag and solver == "xdiag":
        pytest.skip("optional XDiag build")
    m = chain()
    r = glc.nlce(m, order=7, ground_state=True, solver=solver).run()
    iterative = solver != "ed" and glc.has_xdiag
    assert r["solver"] == ("ground_xdiag" if iterative else "ground_ed")
    if iterative:
        assert r["plan"]["orders"][-1]["xdiag_solves"] > 0
    if solver == "xdiag":
        # Small sectors have a documented dense fallback.
        tiny = glc.nlce(m, order=2, ground_state=True, solver=solver).run()
        assert tiny["solver"] == "ground_ed"
    ref = glc.nlce(m, order=7, ground_state=True, solver="ed").run()
    for a,b in zip(r.energy.increments,ref.energy.increments,strict=True):
        assert a == pytest.approx(b, abs=2e-11)


@pytest.mark.parametrize("mode", ["floating","double"])
@pytest.mark.parametrize("backend", ["spin","local"])
def test_thermal_nlce_energy(backend, mode):
    m = glc.model(field=[0,0,1])
    m.add_spin(.5)
    r = glc.nlce(m, order=1, backend=backend, arithmetic=mode, solver="ed", betas=[0,1]).run()
    assert r["solver"] == "full_ed" and r["arithmetic"] == mode
    assert ("products" in r["input"]["model"]) == (backend == "local")
    if mode == "double":
        assert r["precision_bits"] == 53 and r["accumulation_precision_bits"] >= 53
    else:
        assert r["precision_bits"] >= 53 and "accumulation_precision_bits" not in r
    assert r.energy.increments[0] == pytest.approx([0,-.5*math.tanh(.5)],abs=1e-14)


@pytest.mark.parametrize("solver", ["ed","krylov"])
def test_quench_magnetization(solver):
    m = glc.model(field=[0,0,1])
    a = m.add_spin(.5)
    m.add_exchange(a,a,[1],1)
    c = glc.quench_nlce(m, order=2, times=[0,.25], initial=glc.spin_product([1,0,0]), solver=solver)
    c.add_expectation("y",glc.spin("y"))
    r = c.run()
    assert r["solver"] == ("full_ed" if solver=="ed" else "krylov")
    a,b = r.expectation("y").increments
    assert a == pytest.approx([0,-.5*math.sin(.25)],abs=2e-14)
    assert b == pytest.approx([0,0],abs=2e-14)
