"""An Ising expansion must start from the lowest pattern known in its cell."""
from fractions import Fraction as F
from itertools import product
from random import Random

import pytest
import glc

UP, DOWN = [0, 0, 1], [0, 0, -1]


def chain(field=0, xy=(.2, .1), transverse=0, sites=1, spin=.5):
    m = glc.model(glc.unit_cell([1]), field=[transverse, 0, field])
    s = [m.add_spin(spin) for _ in range(sites)]
    for i, a in enumerate(s):
        m.add_exchange(a, s[(i+1) % sites], [int(i+1 == sites)],
                       [[xy[0], 0, 0], [0, xy[1], 0], [0, 0, -1]])
    return m


@pytest.mark.parametrize("algorithm", [None, "clusters", "sites", "abstract_graphs"])
@pytest.mark.parametrize("order,sites,spin", [
    (n, sites, spin) for sites, spin in ((1, .5), (2, 1), (17, .5))
    for n in ([0] if sites == 17 else [0, 2, 4])
])
def test_reversed_domain_is_refused_at_every_order(algorithm, order, sites, spin):
    # Reversing the whole chain gains 2 S h per site. The flipped clusters met
    # at these orders still cost energy, so the recursion alone cannot see it.
    for axis, bad in ((UP, True), (DOWN, False)):
        c = glc.ising(chain(-.24*2*spin, sites=sites, spin=spin), axes=[axis]*sites, order=order,
                      algorithm=algorithm)
        if bad:
            with pytest.raises(ValueError, match="unstable Ising reference"):
                c.run()
        else:
            assert c.run().energy.coefficients[0] < 0


def test_rectangles():
    m = chain(-.24, xy=(0, 0), transverse=.2)
    with pytest.raises(ValueError, match="unstable Ising reference"):
        glc.ising(m, axes=[UP], order=2, algorithm="rectangles").run()


def test_coupled():
    with pytest.raises(ValueError, match="unstable Ising reference"):
        glc.experimental.coupled(glc.ising(chain(-.24), axes=[UP], order=2))


@pytest.mark.skipif(not glc.has_exact, reason="optional GMP build")
def test_rational():
    m = glc.model(field=[0, 0, F(-6, 25)])
    a = m.add_spin(F(1, 2))
    m.add_exchange(a, a, [1], [[F(1, 5), 0, 0], [0, F(1, 10), 0], [0, 0, -1]])
    for axis, bad in ((UP, True), (DOWN, False)):
        c = glc.ising(m, axes=[axis], order=2, arithmetic="rational")
        if bad:
            with pytest.raises(ValueError, match="unstable Ising reference"):
                c.run()
        else:
            c.run()


def test_ties_and_auxiliary_fields_are_allowed():
    glc.ising(chain(), axes=[UP], order=2).run()
    m = glc.model()
    a, b = m.add_spin(.5), m.add_spin(.5)
    m.add_exchange(a, b, [0], 1)
    m.add_exchange(b, a, [1], 1)
    glc.ising(m, axes=[UP, DOWN], order=2).run()
    # The shift makes the requested pattern the ground state of H0.
    glc.ising(chain(-.24), axes=[UP], order=2, auxiliary_field=.5).run()


def test_onsite_matrices_and_tilted_axes():
    # An easy-plane level m=0 below m=1. All levels must be compared.
    for d, bad in ((-1, False), (1, True)):
        m = glc.model()
        a = m.add_spin(1, onsite=[[d, 0, 0], [0, 0, 0], [0, 0, d]])
        m.add_exchange(a, a, [1], [[.1, 0, 0], [0, .1, 0], [0, 0, -.2]])
        c = glc.ising(m, axes=[UP], order=2)
        if bad:
            with pytest.raises(ValueError, match="unstable Ising reference"):
                c.run()
        else:
            c.run()
    m = glc.model(field=[-.144, 0, -.192])   # 0.24 against the axis (0.6, 0, 0.8)
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], -1)
    with pytest.raises(ValueError, match="unstable Ising reference"):
        glc.ising(m, axes=[[.6, 0, .8]], order=2).run()
    glc.ising(m, axes=[[-.6, 0, -.8]], order=2).run()


def test_partly_polarized_level():
    # Neither all up nor all down is lowest: E(m) = .1 m^2 - .05 m, minimum at m=0.
    m = glc.model(field=[0, 0, .05])
    a = m.add_spin(1)
    m.add_exchange(a, a, [1], .1)
    with pytest.raises(ValueError, match="unstable Ising reference"):
        glc.ising(m, axes=[UP], order=2).run()


def test_same_cell_against_integer_enumeration():
    # Four times H0 in lab coordinates, independent of the reference frame.
    rng = Random(8301)
    rejected = accepted = 0
    for n in range(1, 5):
        for _ in range(6):
            h = [rng.randrange(-4, 5) for _ in range(n)]
            j = [rng.randrange(-4, 5) for _ in range(n)]
            m = glc.model(glc.unit_cell([1]))
            sites = [m.add_spin(.5, field=[0, 0, hz]) for hz in h]
            for i, a in enumerate(sites):
                m.add_exchange(a, sites[(i+1) % n], [int(i+1 == n)],
                               [[.2, 0, 0], [0, .1, 0], [0, 0, j[i]]])
            energies = {
                z: sum(-2*h[i]*z[i] + j[i]*z[i]*z[(i+1) % n] for i in range(n))
                for z in product([-1, 1], repeat=n)
            }
            best = min(energies.values())
            for z, energy in energies.items():
                c = glc.ising(m, axes=[[0, 0, s] for s in z], order=0, algorithm="clusters")
                if energy > best:
                    with pytest.raises(ValueError, match="unstable Ising reference"):
                        c.run()
                    rejected += 1
                else:
                    assert c.run().energy.coefficients[0] == pytest.approx(best/(4*n))
                    accepted += 1
    assert rejected and accepted


@pytest.mark.skipif(not glc.has_quad, reason="optional quad build")
def test_quad_and_excitation_requests():
    for sector in (False, True):
        c = glc.ising(chain(-.24), axes=[UP], order=2, arithmetic="quad")
        if sector:
            c.add_excitations()
        with pytest.raises(ValueError, match="unstable Ising reference"):
            c.run()
    glc.ising(chain(-.24), axes=[DOWN], order=2, arithmetic="quad").run()


def test_formal_branch_is_explicit_and_preserves_local_checks():
    m = chain(-.24)
    c = glc.ising(m, axes=[UP], order=2, reference_branch="formal")
    r = c.run()
    assert r["reference_branch"] == r["input"]["expansion"]["reference_branch"] == "formal"
    assert r.energy.coefficients[0] == pytest.approx(-.13)
    c.add_excitations()
    with pytest.raises(ValueError, match="reference_branch"):
        c.run()
    with pytest.raises(ValueError, match="reference_branch"):
        glc.ising(m, axes=[UP], order=2, reference_branch=True)
    # Even a continued branch must fail when a reachable local flip goes unstable.
    with pytest.raises((RuntimeError, ValueError), match="unstable|negative|lower"):
        glc.ising(chain(-2), axes=[UP], order=2, reference_branch="formal").run()
