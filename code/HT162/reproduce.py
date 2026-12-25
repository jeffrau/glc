"""Kawasaki and Tahir-Kheli, J. Magn. Magn. Mater. 15-18, 108 (1980). Mixed-spin paramagnet.

Each site holds an A spin or a B spin at random, with concentrations C_A and C_B. With m = 0 or 1
for the occupation of a site, Eq. (1) is
    H = -Σ_ij m_iᴬ m_jᴬ [I₀ᴬᴬ Sᶻ_i Sᶻ_j + I₊ᴬᴬ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)] - (the same for BB)
        - 2 Σ_ij m_iᴬ m_jᴮ [I₀ᴬᴮ Sᶻ_i Sᶻ_j + I₊ᴬᴮ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)/2].
The sums count every AA and BB pair twice and every AB pair once, so each bond has -2 I₀ Sᶻ Sᶻ.
Second and fourth frequency moments at infinite temperature on the simple cubic and fcc lattices.

The 1/2 in the AB term is probably a misprint. For I₀ = I₊ it breaks the spin rotation symmetry
that the second moments in Eq. (2) have. The calculation is done as printed and also without the 1/2.
"""
import json
import numpy as np
import glc

# One site has five states, two of an A spin 1/2 and three of a B spin 1. The average over all
# states at infinite temperature gives the concentrations C_A = 2/5 and C_B = 3/5.
spin_operators = {}
for species, S, states in [("A", 1/2, slice(0, 2)), ("B", 1, slice(2, 5))]:
    m = np.arange(S, -S-1, -1)
    raising = np.diag(np.sqrt(S*(S + 1) - m[1:]*(m[1:] + 1)), 1)
    for axis, matrix in [("x", (raising + raising.T)/2), ("y", (raising - raising.T)/2j),
                         ("z", np.diag(m))]:
        operator = np.zeros((5, 5), dtype=matrix.dtype)
        operator[states, states] = matrix
        spin_operators[species + axis] = operator.tolist()

lattices = {"sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]]}
exchanges = {  # (I₀, I₊) for the pairs AA, AB and BB
    "iso": [(1, 1), (1, 1), (1, 1)],
    "mixed": [(1, 0.5), (-0.5, 1), (0.5, -1)],
    "decoupled": [(1, 1), (0, 0), (1, 1)],
    "easy": [(0.5, 1), (1, 0.5), (-1, 1)],
    "planar": [(0, 1), (0.5, 0.5), (1, 0)],
}

data = {"as printed": {}, "without 1/2": {}}
for lattice, vectors in lattices.items():
    for name, (AA, AB, BB) in exchanges.items():
        for reading, factor in [("as printed", 1/2), ("without 1/2", 1)]:
            cell = glc.unit_cell(*vectors)
            model = glc.model(cell)
            site = model.add_local(np.zeros((5, 5)).tolist(), spin_operators, [0, 0, 0])
            bonds = glc.neighbours(cell)
            AB_bond = (AB[0], factor*AB[1])
            for i, j, (I0, I_plus) in [("A", "A", AA), ("A", "B", AB_bond),
                                       ("B", "A", AB_bond), ("B", "B", BB)]:
                for axis, I in [("x", I_plus), ("y", I_plus), ("z", I0)]:
                    model.add_product(bonds, i + axis, j + axis, -2*I)

            calc = glc.frequency_moments(model, order=4)
            for operator in ("Az", "Bz", "Ax", "Bx"):
                calc.add_observable(operator, glc.operator(site, operator))
            result = calc.run()
            for i in range(3):  # wavevector K = (i/4) of the first reciprocal lattice vector
                data[reading][f"{lattice},{name},{i}"] = {
                    a + b: result.frequency_moments(a, b, momentum=[i/4, 0, 0], per="cell").real
                    for a, b in [("Az", "Az"), ("Az", "Bz"), ("Ax", "Ax"), ("Ax", "Bx")]}

with open("result.json", "w") as f:
    json.dump(data, f)
