"""Glide of a fully frustrated ladder in a cell containing two rungs."""
from fractions import Fraction
import glc
import numpy as np


def ladder():
    block = glc.block()
    left = block.add_spin(spin=Fraction(1, 2), position=[0, 0, -.25])
    right = block.add_spin(spin=Fraction(1, 2), position=[0, 0, .25])
    block.add_exchange(left, right, 1)
    m = glc.model()
    a, b = m.add_site(block), m.add_site(block, [.5])
    for src, dest, shift in [(a, b, [0]), (b, a, [1])]:
        for i in (left, right):
            for j in (left, right):
                m.add_exchange(src[i], dest[j], shift, 1)
    glide = dict(rotation=np.diag([1, 1, -1]), translation=[.5, 0, 0])
    calc = glc.local_product(m, order=3, symmetry=dict(
        enabled=True, action="explicit", generators=[glide], require_reduction=True))
    calc.add_two_particle(momenta=[[.17, 0, .33]])
    calc.add_dynamical_structure_factor({"spin": glc.spin([0, 0, 1])})
    return calc.request()


if __name__ == "__main__":
    result = glc.run(ladder())
    for point in result.spectrum([[.17, 0, z] for z in [0, .5, 1]], at=.2):
        group, = point["degenerate_groups"]
        print(point["q"], group["summed_tensor"][0][0][0])
