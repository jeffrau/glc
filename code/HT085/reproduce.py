"""Rosner et al., Phys. Rev. Lett. 88, 186405 (2002), Fig. 3. Li2VOSiO4.

Spin-1/2 Heisenberg model on the square lattice, Eq. (2),
    H = Σ_ij J_ij S_i·S_j,
with J1 between nearest neighbours and J2 along both diagonals, J2 = 6.1 K and J2/J1 = 10.
High-temperature series for the internal energy and the uniform susceptibility per spin
through β⁹. The preprint (cond-mat/0110003) has another figure, with J2 = 9 K.
"""
import json
import glc

J1, J2 = "0.61", "6.1"  # K, as text so that they are exact

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), J1)
model.add_exchange(glc.neighbours(cell, shell=2), J2)

# Order 10 gives the energy and the susceptibility through β⁹. There are over 100,000 graphs. max_clusters
# adds a count limit to the workspace budget.
calc = glc.high_temperature(model, order=10, arithmetic="rational", algorithm="abstract_graphs",
                            limits={"max_clusters": 300_000})
calc.add_observable("Sz", glc.spin("z"))
result = calc.run()

with open("result.json", "w") as f:
    json.dump({"energy": result.energy.coefficients_text,
               "susceptibility": result.susceptibility("Sz").coefficients_text}, f)
