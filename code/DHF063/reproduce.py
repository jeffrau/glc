"""Vidal, Thomale, Schmidt and Dusuel, Phys. Rev. B 80, 081104(R) (2009). Toric code in a field.

    H = -J Σ_s A_s - J Σ_p B_p - h_y Σ_i σʸ_i,  Eq. (1),
with A_s = Π σˣ on a star and B_p = Π σᶻ on a plaquette. The paper notes that its spectrum is
also that of the quantum compass model on the square lattice,
    H = -J Σ_r τᶻ_r τᶻ_{r+x} - h_y Σ_r τˣ_r τˣ_{r+y},
where τᶻ_r τᶻ_{r+x} = ±1 are the values of the A_s and B_p. The compass model is used here.
It has one Pauli spin τ for each spin σ.

Series in t = h_y/J at J = 1 about the state with every A_s = B_p = 1, for the ground-state
energy and for the energy of one flipped spin τ, which stands for two neighbouring defects.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
r = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
# τ = 2S, so -ττ = -4 SS. The zz bonds are the unperturbed part and the xx bonds carry t.
model.add_exchange(r, r, [1, 0], [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
model.add_exchange(r, r, [0, 1], [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])

# Exact fractions, as in the paper, need algorithm="sites". Tenth order has more than the default
# limit of 100,000 clusters.
calc = glc.ising(model, axes=[[0, 0, 1]], order=10, algorithm="sites", arithmetic="rational",
                 limits={"max_clusters": 400_000})
energy = calc.run(threads=8).energy

calc = glc.ising(model, axes=[[0, 0, 1]], order=8, algorithm="sites", arithmetic="rational")
calc.add_excitations()
flip = calc.run(threads=8).band_series([0, 0])  # lowest at zero momentum

with open("result.json", "w") as f:
    json.dump({"energy": [str(c) for c in energy.coefficients],
               "gap": [str(c) for c in flip.coefficients]}, f)
