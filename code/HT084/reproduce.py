"""Rosner, Singh, Zheng, Oitmaa and Pickett, Phys. Rev. B 67, 014416 (2003), Table I.

Spin-1/2 Heisenberg model on the square lattice, Eq. (1),
    H = Σ_ij J_ij S_i·S_j,
with J1 between nearest neighbours and J2 along both diagonals. High-temperature series for
the uniform susceptibility and the internal energy per spin, complete through β⁹.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])

# At each order the series is a homogeneous polynomial in J1 and J2. The highest degree is
# ten, for the energy at β⁹. Eleven ratios J2/J1 fix it. There is one more here.
couplings = [(1, 0), (0, 1), (1, 1), (1, -1), (1, 2), (1, -2),
             (2, 1), (2, -1), (2, 3), (2, -3), (3, 1), (3, -1)]  # (J1, J2)

data = []
for J1, J2 in couplings:
    model = glc.model(cell, spin=0.5)
    if J1:
        model.add_exchange(glc.neighbours(cell), J1)
    if J2:
        model.add_exchange(glc.neighbours(cell, shell=2), J2)
    # The order counts two powers of β that belong to the field, so 11 gives T χ through β⁹. There are over
    # 100,000 graphs. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=11, arithmetic="rational", algorithm="abstract_graphs",
                                limits={"max_clusters": 4_000_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    data.append({"J1": J1, "J2": J2, "chi": result.susceptibility("Sz").coefficients_text,
                 "U": result.energy.coefficients_text})

with open("result.json", "w") as f:
    json.dump(data, f)
