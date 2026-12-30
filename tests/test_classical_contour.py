"""Cauchy checks of finite classical models, independent of the series engine.

The only inputs to the numerical reference are physical samples and their
positive weights. No monomial integrals, series division or linked weights.
"""
import cmath
from itertools import product
import math
import random
import sys

import pytest
import glc


def csum(values):
    values = list(values)
    return complex(math.fsum(z.real for z in values), math.fsum(z.imag for z in values))


def finite_samples(rows, sites, signs):
    # Each row is (measure weight, energy, M, A(q), B(q)).
    rows = list(rows)
    assert all(w > 0 for w, *_ in rows)
    lo, hi = min(r[1] for r in rows), max(r[1] for r in rows)
    center = (hi+lo)/2
    mass = math.fsum(r[0] for r in rows)
    # Every shifted Boltzmann weight has positive real part throughout
    # |beta| * (hi-lo)/2 < pi/2. Thus Z has no zeros there, and the
    # principal logarithm of the shifted sum is analytic on the disk.
    bound = math.pi/(hi-lo) if hi > lo else math.inf

    def evaluate(beta):
        if abs(beta) >= bound:
            raise ValueError("contour exceeds zero-free disk")
        weights = [w*cmath.exp(-beta*(energy-center)) for w, energy, *_ in rows]
        z = csum(weights)
        assert z.real > 0

        def mean(values):
            return csum(w*v for w, v in zip(weights, values, strict=True))/z

        energy = mean(row[1] for row in rows)
        m = mean(row[2] for row in rows)
        m2 = mean((row[2]-m)**2 for row in rows)
        m4 = mean((row[2]-m)**4 for row in rows)
        # Conjugate each configuration's amplitude, never the analytic
        # thermal mean. Conjugating beta would destroy the contour identity.
        a = mean(row[3].conjugate() for row in rows)
        b = mean(row[4] for row in rows)
        ab = mean(row[3].conjugate()*row[4] for row in rows)
        return dict(log_z=(signs*math.log(2)+cmath.log(z/mass)-beta*center)/sites,
                    energy=energy/sites, moment=m/sites, variance=m2/sites,
                    susceptibility=beta*m2/sites, fourth=beta**4*(m4-3*m2*m2)/sites,
                    covariance=(ab-a*b)/sites)

    return evaluate, bound


def cauchy(evaluate, bound, order, *, samples=128):
    """Two radii and two angular resolutions, as in the finite ED verifier."""
    radius = min(1., .68*bound)
    if samples % 2 or samples//2 <= order:
        raise ValueError("too few contour samples")
    checks = []
    for r in (radius, .83*radius):
        points = [cmath.exp(1j*math.tau*j/samples) for j in range(samples)]
        rows = [evaluate(r*z) for z in points]
        for step in (1, 2):
            result = {}
            for key in rows[0]:
                peak = max(abs(row[key]) for row in rows)
                for k in range(order+1):
                    terms = (rows[j][key]*points[j]**(-k) for j in range(0, samples, step))
                    estimate = csum(terms)*(step/samples)/r**k
                    floor = 16*sys.float_info.epsilon*max(1., peak)/r**k
                    result[key, k] = estimate, floor
            checks.append(result)
    values = {}
    for key, (value, _) in checks[0].items():
        uncertainty = max(max(abs(value-est[key][0]), est[key][1]) for est in checks)
        if not uncertainty <= 2e-13*max(1., abs(value)):
            raise ArithmeticError(f"unresolved contour estimate {key}, uncertainty {uncertainty}")
        values[key] = value
    return values


def verify(model, sites, signs, rows, operator, other, q, order, *, symmetry=None):
    # Complete the reference before asking GLC for any result.
    expected = cauchy(*finite_samples(rows, sites, signs), order)
    calc = glc.high_temperature(model, order=order, field_order=4, symmetry=symmetry,
                                limits={"thermal_graphs": False} if symmetry else None)
    calc.add_observable("M", operator)
    calc.add_static_structure_factor({"A": operator, "B": other}, momenta=[[0], [q]])
    r = calc.run(threads=1)
    if symmetry:
        for name in ("thermal", "static_structure"):
            info = r["symmetry"]["passes"][name]
            assert info["verified_operations"] == 2
            assert info["clusters_reused"] > 0
        assert r["classical"]["cache_hits"] == 0
    assert r["algorithm"] == "clusters"
    actual = dict(log_z=r.log_partition(), energy=r.energy, moment=r.expectation("M"),
                  variance=r.variance("A"), susceptibility=r.susceptibility("M"),
                  fourth=r.field_derivative("M", 4), covariance=r.covariance("A", "B", momentum=[q]))
    for key, series in actual.items():
        last = order-1 if key in ("energy", "moment", "susceptibility") else order
        assert len(series.coefficients) == last+1
        for k, value in enumerate(series.coefficients):
            assert value == pytest.approx(expected[key, k], rel=2e-13, abs=2e-13), (key, k)
    # Independently test the thermodynamic part of the block expansion
    # against the same finite quadrature and Cauchy coefficients.
    calc = glc.high_temperature(
        model, order=order, field_order=4, symmetry=symmetry)
    calc.add_observable("M", operator)
    r = calc.run(threads=1)
    assert r["algorithm"] == "renormalized"
    block = dict(log_z=r.log_partition(), energy=r.energy, moment=r.expectation("M"),
                 susceptibility=r.susceptibility("M"), fourth=r.field_derivative("M", 4))
    for key, series in block.items():
        assert series.order == actual[key].order
        for k, value in enumerate(series.coefficients):
            assert value == pytest.approx(expected[key, k], rel=2e-13, abs=2e-13), (key, k)
    return expected


@pytest.mark.parametrize("seed", [37, 83, 123])
def test_finite_ring_all_signs(seed):
    # Six sites and six physical links, including the closing bond. A single
    # repeated cell without intercell exchange is an actual finite ring.
    rng = random.Random(seed)
    n = 6
    strengths = [rng.uniform(-.14, .14) for _ in range(n)]
    fields = [rng.uniform(-.08, .08) for _ in range(n)]
    moments = [rng.uniform(-.6, .6) for _ in range(n)]
    model = glc.model()
    atoms = []
    for i in range(n):
        axis = [1-i % 2, i % 2, 0]
        atoms.append(model.add_spin(glc.classical_ising(axis=axis), [i/n],
                                    field=[h*fields[i] for h in axis]))
    for i, j in enumerate(strengths):
        tensor = [[0]*3 for _ in range(3)]
        tensor[i % 2][1-i % 2] = j
        model.add_exchange(atoms[i], atoms[(i+1) % n], [0], tensor)
    phases = [cmath.exp(1j*math.tau*i/n) for i in range(n)]

    def states():
        for spins in product((-1, 1), repeat=n):
            h = sum(s*(strengths[i]*spins[(i+1) % n]-fields[i]) for i, s in enumerate(spins))
            v = [w*s for w, s in zip(moments, spins)]
            yield (1, h, sum(v), sum(p*s for p, s in zip(phases, v)),
                   sum(p*s for p, s in zip(phases, spins)))
    expected = verify(model, n, n, states(), glc.spin([1, 1, 0], weights=moments),
                      glc.spin([1, 1, 0]), 1, 6)
    assert abs(expected["covariance", 1].imag) > 1e-6
    assert abs(expected["covariance", 6]) > 1e-10


def test_continuous_dimer():
    # At p=4 the largest planar degree is ten for two linear insertions
    # and four quadratic potentials. Four field derivatives enter with
    # their own beta^4. The sphere needs degree six. Twelve circle points,
    # a four-node Gauss-Legendre rule in z and eight azimuths suffice.
    x, y, z = glc.spin_components()
    m = glc.model(field=[.1, 0, -.1])
    a = m.add_spin(glc.classical_planar(), [0], onsite=x*y/5)
    b = m.add_spin(glc.classical_heisenberg(), [.375], g=2)
    term = m.add_exchange(a, b, [0], [[0, .25, 0], [0, 0, -.125], [0, 0, 0]])
    q = .625

    def quadrature():
        for i, branch, sign, j in product(range(12), (-1, 1), (-1, 1), range(8)):
            c, d = math.cos(math.tau*i/12), math.sin(math.tau*i/12)
            t = sign*math.sqrt((3+branch*2*math.sqrt(6/5))/7)
            w = (18-branch*math.sqrt(30))/36
            u = math.sqrt(1-t*t)*math.cos(math.tau*j/8)
            v = math.sqrt(1-t*t)*math.sin(math.tau*j/8)
            link = .25*c*v-.125*d*t
            h = link + c*d/5-.1*c-.2*u+.2*t
            yield (w, h, c+2*u, c+2*u*cmath.exp(1j*math.tau*q*.375),
                   link*cmath.exp(1j*math.tau*q*.1875))
    expected = verify(m, 2, 0, quadrature(), glc.moment([1, 0, 0]),
                      glc.bond_energy(term), q, 4)
    assert abs(expected["covariance", 4].imag) > 1e-9


@pytest.mark.parametrize("reduce", [False, True])
def test_mixed_symmetry_quadrature(reduce):
    # Reflection exchanges two different local Ising axes and swaps the
    # components of a planar spin. Neither operation alone is a symmetry.
    # Compare both solver paths directly with 4 sign pairs x 12 angles.
    x, y, z = glc.spin_components()
    model = glc.model()
    p = model.add_spin(glc.classical_planar(), [.5], field=[.04,.04,0], onsite=x*y/10)
    a = model.add_spin(glc.classical_ising(axis=[1,0,0]), [.25], field=[.08,0,0])
    b = model.add_spin(glc.classical_ising(axis=[0,1,0]), [.75], field=[0,.08,0])
    model.add_exchange(p, a, [0], [[.17,0,0],[-.04,0,0],[0,0,0]])
    model.add_exchange(p, b, [0], [[0,-.04,0],[0,.17,0],[0,0,0]])
    model.add_exchange(a, b, [0], [[0,.085,0],[0,0,0],[0,0,0]])
    reflection = dict(rotation=[[-1,0,0],[0,1,0],[0,0,1]], spin=[[0,1,0],[1,0,0],[0,0,1]])
    sym = dict(enabled=True, action="explicit", generators=[reflection])
    q = .625
    phase = cmath.exp(1j*math.tau*q/4)

    def states():
        # The highest Fourier harmonic at beta^4 is 2*4 + 2 = 10.
        for j, left, right in product(range(12), (-1,1), (-1,1)):
            u, v = math.cos(math.tau*j/12), math.sin(math.tau*j/12)
            h = (.17*(u*left+v*right) - .04*(v*left+u*right) + .085*left*right
                 + u*v/10 - .04*(u+v) - .08*(left+right))
            ends = left/phase + right*phase
            yield (1, h, u+v+left+right, u+v+ends, ends)

    expected = verify(model, 3, 2, states(), glc.spin([1,1,0]),
                      glc.spin([1,1,0], weights=[0,1,1]), q, 4,
                      symmetry=sym if reduce else False)
    assert abs(expected["covariance", 4]) > 1e-6


def test_contour_guards():
    evaluate, bound = finite_samples([(1, -1, 1, 1, 1), (1, 1, -1, -1, -1)], 1, 1)
    with pytest.raises(ValueError, match="zero-free"):
        evaluate(1j*bound)
    with pytest.raises(ValueError, match="too few"):
        cauchy(evaluate, bound, 4, samples=8)
    with pytest.raises(ArithmeticError, match="unresolved"):
        cauchy(evaluate, bound, 4, samples=12)


def test_xy_triangle_currents_and_static_insertions():
    # Seven equally spaced angles integrate every vertex up to degree six.
    # The explicit finite sum supplies a simultaneous check of the two kernels.
    m = glc.model()
    angles = [(math.cos(j*math.tau/7), math.sin(j*math.tau/7)) for j in range(7)]
    fields = [(.08, -.06), (0., .12), (-.11, .04)]
    sites = [m.add_spin(glc.classical_spin(2), [i/3], field=[hx, hy, 0])
             for i, (hx, hy) in enumerate(fields)]
    links = [.12, -.09, -.13]
    for i, j in enumerate(links):
        m.add_exchange(sites[i], sites[(i+1)%3], [0], j)
    q = .75
    phases = [cmath.exp(1j*math.tau*q*i/3) for i in range(3)]

    def states():
        for s in product(angles, repeat=3):
            h = sum(links[i]*(x*s[(i+1)%3][0]+y*s[(i+1)%3][1])
                    - fields[i][0]*x - fields[i][1]*y for i, (x, y) in enumerate(s))
            v = [.3*x-.2*y for x, y in s]
            yield (1, h, sum(v), sum(p*t for p, t in zip(phases, v)),
                   sum(p*y for p, (x, y) in zip(phases, s)))

    verify(m, 3, 0, states(), glc.spin([.3, -.2, 0]), glc.spin([0, 1, 0]), q, 4)


def test_vector_blocks_anisotropic_triangle():
    # The largest harmonic through order six is eight, including
    # the two M insertions in the variance. Nine angles integrate it.
    model = glc.model()
    fields = [(0.07, -0.03), (0.03, -0.02), (-0.02, 0.04)]
    bonds = [(0.13, 0.04, -0.09, 0.03), (0.06, -0.07, 0.02, 0.05),
             (-0.06, 0.01, 0.09, -0.03)]
    sites = [model.add_spin(glc.classical_spin(2), field=[a, b, 0]) for a, b in fields]
    for i, (a, b, c, d) in enumerate(bonds):
        model.add_exchange(sites[i], sites[(i+1) % 3], [0], [[a, b, 0], [c, d, 0], [0, 0, 0]])
    angles = [(math.cos(math.tau*i/9), math.sin(math.tau*i/9)) for i in range(9)]

    def states():
        for s in product(angles, repeat=3):
            energy = -sum(x*h+y*k for (x, y), (h, k) in zip(s, fields))
            for i, (a, b, c, d) in enumerate(bonds):
                x, y = s[i]
                u, v = s[(i+1) % 3]
                energy += x*(a*u+b*v) + y*(c*u+d*v)
            moment = sum(x-0.5*y for x, y in s)
            yield 1, energy, moment, moment, moment

    verify(model, 3, 0, states(), glc.spin([1, -0.5, 0]), glc.spin([1, -0.5, 0]), 0, 6)
