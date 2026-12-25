"""Barnes, Riera and Tennant, Phys. Rev. B 59, 11384 (1999). Alternating spin-1/2 chain.

    H = Σ_m [S_{m,a}·S_{m,b} + α S_{m,b}·S_{m+1,a}]
Series in α about decoupled dimers for the ground-state energy, the one-magnon
dispersion and the one-magnon neutron intensity. The paper calls the distance between
dimers b, and the distance between the two spins of a dimer d. Here d = b/2.
"""
import json
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# Exchange inside a block is the unperturbed part. The rest is multiplied by α.
calc = glc.local_product(model, blocks=[[a, b]], order=9)  # The paper stops at α⁹.
momenta = [[(j + 0.5)/60] for j in range(60)]
calc.add_excitations(momenta=momenta)
calc.add_dynamical_structure_factor({"Sz": glc.spin("z")})
result = calc.run()

# The three triplet states are equivalent. Keep the hopping of the first.
hopping = [[shift[0], [c.real for c in series]]
           for (i, j, shift), series in result.hopping.items() if i == j == 0]
# Amplitudes for Sᶻ on spin a ("b" = 0) to create a triplet "delta" dimers away.
amplitude = [[x["delta"][0], [c[0] for c in x["coefficients"]]]
             for x in result["dynamics"]["probes"][0]["transition_amplitudes"] if x["b"] == 0]
intensity = [[q, result.one_particle_weight("Sz", momentum=[q]).coefficients] for q, in momenta]

data = {"energy": result.energy.coefficients, "hopping": hopping,
        "amplitude": amplitude, "intensity": intensity}
with open("result.json", "w") as f:
    json.dump(data, f)
