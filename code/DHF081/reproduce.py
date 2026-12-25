"""Hermele, Fisher and Balents, Phys. Rev. B 69, 064404 (2004). Easy-axis pyrochlore antiferromagnet.

    H = Jz/2 Σ_t (Sᶻ_t)² + J⊥/2 Σ_<ij> (S⁺_i S⁻_j + h.c.),  Eqs. (2) to (4),
for spin 1/2, where Sᶻ_t is the total Sᶻ of tetrahedron t. Up to a constant this is the XXZ model
with Jz and J⊥ on nearest-neighbour bonds. Energy in powers of J⊥ with Jz = 1, about one of the
ice states, which have Sᶻ_t = 0 on every tetrahedron.
"""
import json
import glc

# Three primitive cells of the fcc lattice, with 12 spins and 6 tetrahedra.
cell = glc.unit_cell([.5, .5, 1], [-.5, 1, .5], [.5, .5, 0])
corners = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
spins = [cell.add_site([x/8, k/2 + y/8, k/2 + z/8]) for k in range(3) for x, y, z in corners]

# An ice state with two flippable hexagons per cell, on which up and down spins alternate.
ice = [1, -1, -1, 1,  1, -1, 1, -1,  1, 1, -1, -1]

data = {}
# Without a field all ice states have the same energy until J_ring connects them at third order.
# The calculation without a field therefore stops there. A weak field h along the direction of
# each spin separates this state from the others. J_ring then appears squared in the sixth-order
# energy. See compare.py.
for name, h, order in [("no field", 0, 3), ("field", "1/100000000000000", 6)]:
    model = glc.model(cell, spin=0.5, field=[0, 0, h])
    for spin, direction in zip(spins, ice):
        model.set_g(spin, direction)
    model.add_exchange(glc.neighbours(cell), 1)
    # Exact fractions, because the sixth order contains terms as large as 1/h.
    calc = glc.ising(model, axes=[[0, 0, s] for s in ice], order=order, arithmetic="rational")
    data[name] = [str(e) for e in calc.run(threads=8).energy_per_cell.coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
