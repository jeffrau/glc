"""Singh and Gelfand, Phys. Rev. B 52, R15695 (1995), Tables I and II.

Spin-1/2 antiferromagnet on the square lattice, Eq. (1) with Jz = 1,
    H = Σ_<ij> [Sᶻ_i Sᶻ_j + α (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)],  α = J⊥/Jz,
expanded in α about the Néel state. Magnon hopping amplitudes t(r) through α¹⁰
and the one-magnon spectral weight A(q) through α⁹.

Rotating every spin of one sublattice by π about y turns the Néel state into a
ferromagnet with one site per cell: Sˣ and Sᶻ change sign there and Sʸ does not.
So r is a lattice vector of the square lattice, and Sʸ keeps its momentum q.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])

def expansion(order):
    # The weight at order 9 needs more clusters than the default limit of 100,000.
    return glc.ising(model, axes=[[0, 0, 1]], order=order, algorithm="sites",
                     symmetry=True, limits={"max_clusters": 1_500_000})

calc = expansion(10)
calc.add_excitations()
hopping = [[r[:2], [c.real for c in series]]
           for (_, _, r), series in calc.run(threads=8).hopping.items()]

# At order 9 the weight has harmonics up to |r| = 9. A 20 x 20 grid of momenta
# separates them. Momenta are in units of 2π.
grid = [[i/20, j/20] for i in range(20) for j in range(20)]
calc = expansion(9)
calc.add_excitations(momenta=grid)
calc.add_dynamical_structure_factor({"Sy": glc.spin("y")})
result = calc.run(threads=8)
weight = [result.one_particle_weight("Sy", momentum=q).coefficients for q in grid]

with open("result.json", "w") as f:
    json.dump({"hopping": hopping, "weight": weight}, f)
