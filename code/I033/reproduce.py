"""Oitmaa and Zheng, Phys. Rev. B 54, 3022 (1996). Spin-1/2 J1-J2 model on the square lattice.

    H = Σ_<ij> [Sᶻ_i Sᶻ_j + x (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)] + y Σ_[ij] [the same],
with first neighbours <ij>, second neighbours [ij] and y = J2/J1, expanded in x about an
ordered Ising state.

1. Energy at y = 1/2 to order x³ for the band states <k> of Fig. 6, and dE/dy at x = 0. The
   spins change sign from row to row and after every k columns. <1> is the Néel state and
   <∞> the collinear state, with alternating rows.
2. Energy and moment of the collinear state at y = 0.7 to order x⁹, for Figs. 2 and 3.
"""
import json
import glc

data = {}

for k in [1, 2, 3, 4, "inf"]:
    width = 1 if k == "inf" else 2*k
    cell = glc.unit_cell([width, 0], [0, 2])
    axes = []  # direction of each spin in the Ising state
    for column in range(width):
        for row in range(2):
            cell.add_site([column, row])
            block = 0 if k == "inf" else column//k
            axes.append([0, 0, (-1)**(row + block)])
    diagonals = glc.neighbours(cell, shell=2)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    model.add_exchange(diagonals, 1/2)
    calc = glc.ising(model, axes=axes, order=3, algorithm="sites", symmetry=True)
    # At x = 0, dE/dy is the expectation value of Σ Sᶻ_i Sᶻ_j over the second neighbours.
    calc.add_observable("SzSz", glc.bond_operator(diagonals, [[0, 0, 0], [0, 0, 0], [0, 0, 1]]))
    result = calc.run()
    data[k] = {"dE/dy": result.expectation("SzSz").coefficients[0],
               "E": result.energy.coefficients}

# Rotating every second row by π about y makes the collinear state a ferromagnet with one
# site per cell. Sˣ and Sᶻ change sign on bonds between neighbouring rows.
y = 0.7
cell = glc.unit_cell([1, 0], [0, 1])
site = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
for step, J in [([0, 1], 1), ([1, 0], 1), ([1, 1], y), ([1, -1], y)]:
    s = 1 if step[1] == 0 else -1
    model.add_exchange(site, site, step, [[s*J, 0, 0], [0, J, 0], [0, 0, s*J]])
# With eight neighbours there are far more clusters than the default limit of 100,000.
calc = glc.ising(model, axes=[[0, 0, 1]], order=9, algorithm="sites", symmetry=True,
                 limits={"max_clusters": 12_000_000})
calc.add_observable("M", glc.spin("z"))
result = calc.run(threads=8)
data["stripe"] = {"E": result.energy.coefficients, "M": result.expectation("M").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
