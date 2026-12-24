"""Square Heisenberg–Ising model. The expansion parameter is α = J⊥/Jz with Jz = 1."""
import json
import glc

# The two sites form the Néel cell. A magnon hops within a single sublattice.
cell = glc.unit_cell([1, 1, 0], [1, -1, 0], [0, 0, 1], dimension=2)
cell.add_site([0, 0])
cell.add_site([1, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=10, algorithm="sites", symmetry=True)
calc.add_observable("ms", glc.spin("z", weights=[1, -1]))
calc.add_excitations(momenta=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0]], evaluate_at=0.2)
spectrum = calc.run(threads=4)
hopping = [[d, [v.real for v in series]] for (a, b, d), series in spectrum.hopping.items() if a == b == 0]

# For the weight, rotate the down sublattice by π about y. This preserves Sy.
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
# The 20 × 20 grid separates every displacement through ninth order.
grid = [[i/20, j/20, 0] for i in range(20) for j in range(20)]
# Ninth-order projected correlations exceed 100,000 translated clusters.
calc = glc.ising(model, axes=[[0, 0, 1]], order=9, algorithm="sites", symmetry=True,
                 limits={"max_clusters": 1500000})
calc.add_excitations(momenta=grid)
calc.add_dynamical_structure_factor({"y": glc.spin("y")})
pole = calc.run(threads=4)
# The physical xx and yy residues coincide by axial symmetry.
weights = [[2*v for v in pole.one_particle_weight("y", momentum=q).coefficients] for q in grid]
with open("result.json", "w") as f:
    json.dump({"hopping": hopping, "weights": weights}, f, indent=2, allow_nan=False)
