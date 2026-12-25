"""Hunter, Jenkins and Tinsley, J. Phys. A 23, 4547 (1990), Tables 3 and 4.

Ising model with spin S' on sublattice A and spin S on sublattice B of a bipartite lattice,
    H = -J Σ_<ij> σ_i s_j - H (Σ_A σ_i + Σ_B s_j),
with σ = -S', ..., S' and s = -S, ..., S. High-temperature series in K = J/kT for the
susceptibility and specific heat per site at H = 0, on the square, sc and bcc lattices.
"""
import json
import glc

# Unit cell with two sites, and the positions of A and B.
lattices = {
    "sq": ([[1, 1], [1, -1]], [0, 0], [1, 0]),
    "sc": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], [0, 0, 0], [1, 0, 0]),
    "bcc": ([[2, 0, 0], [0, 2, 0], [0, 0, 2]], [0, 0, 0], [1, 1, 1]),
}
# The paper gives polynomials in S(S+1) and S'(S'+1). These ten pairs (S', S) fix them.
spins = [(a, b) for a in (1/2, 1, 3/2) for b in (1/2, 1, 3/2)] + [(1, 2)]

data = {}
for lattice, (vectors, position_A, position_B) in lattices.items():
    cell = glc.unit_cell(*vectors)
    A = cell.add_site(position_A)
    B = cell.add_site(position_B)
    data[lattice] = []
    for S_A, S_B in spins:
        model = glc.model(cell, spin={A: S_A, B: S_B})
        model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])

        # The order counts two powers of 1/T that belong to the field,
        # so 7 gives the susceptibility through K⁵. The paper's specific heat ends at K⁶.
        calc = glc.high_temperature(model, order=7, algorithm="abstract_graphs")
        calc.add_observable("Sz", glc.spin("z"))
        result = calc.run()
        data[lattice].append({
            "S_A": S_A, "S_B": S_B,
            "log Z": list(result.log_partition().coefficients),
            "T chi": list(result.susceptibility("Sz").coefficients[1:]),
        })

with open("result.json", "w") as f:
    json.dump(data, f)
