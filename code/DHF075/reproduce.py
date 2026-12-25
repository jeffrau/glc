"""Schmidt and Uhrig, Phys. Rev. Lett. 90, 227204 (2003), cond-mat/0211627.

Alternating spin-1/2 chain, Eq. (10),
    H = Σ_i [S_{2i}·S_{2i+1} + λ S_{2i}·S_{2i-1}].
One spin operator Sᶻ_j acts on the ground state. I_1 and I_2 are its total weights on states
with one and with two triplons, Eq. (13). Expansion in λ about isolated dimers, with the
operator through order 7 as in the paper.
"""
import json
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)

# The exchange inside a dimer is the unperturbed part. The other is multiplied by λ.
calc = glc.local_product(model, blocks=[[a, b]], order=7)
calc.add_two_particle()
calc.add_dynamical_structure_factor({"Sz_a": glc.spin("z", site=a)})
result = calc.run(threads=8)

# The weight of one spin operator is the average over momentum of the weight of its Fourier
# transform. At this order 32 momenta give the average exactly.
momenta = [[i/32] for i in range(32)]
one = [point.total_weight_series("Sz_a").coefficients for point in result.spectrum(momenta)]
two = [point.total_weight("Sz_a").coefficients for point in result.pair_weight_series(momenta)]

with open("result.json", "w") as f:
    json.dump({"one": one, "two": two}, f)
