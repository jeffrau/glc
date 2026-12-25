"""Pierre, Bernu and Messio, SciPost Phys. 17, 105 (2024). Spin-1/2 Heisenberg models on many lattices.

    H = Σ_<ij> J_ij S_i·S_j - h Σ_i Sᶻ_i.
The paper writes the exchange as -2J_l, so its J_l is -J_ij/2. High-temperature series per spin
for the heat capacity C and the uniform susceptibility χ at h = 0.
"""
import json
from math import sqrt
import glc

def series(model, order, arithmetic=None):
    """C through βᴺ and χ through βᴺ⁻¹, for order N."""
    # The largest lattices have far more than the default limit of 100,000 clusters.
    calc = glc.high_temperature(model, order=order, symmetry=True, arithmetic=arithmetic,
                                limits={"max_clusters": 90_000_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    return {"C": result.heat_capacity().coefficients, "chi": result.susceptibility("Sz").coefficients}

data = {}

# One exchange J = 1 between nearest neighbours. Primitive vectors, positions of the spins in
# units of them, and the order. Exact fractions.
triangular = [[1, 0], [1/2, sqrt(3)/2]]
lattices = {
    "chain":      ([[1]], [[0]], 20),
    "square":     ([[1, 0], [0, 1]], [[0, 0]], 13),
    "triangle":   (triangular, [[0, 0]], 11),
    "kagome":     (triangular, [[0, 0], [1/2, 0], [0, 1/2]], 14),
    "sc":         ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 0]], 11),
    "bcc":        ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], [[0, 0, 0]], 10),
    "fcc":        ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], [[0, 0, 0]], 9),
    "pyrochlore": ([[0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0]],
                   [[0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]], 11),
}
models = {}
for name, (vectors, positions, order) in lattices.items():
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    for r in positions:
        cell.add_site(r)
    models[name] = glc.model(cell, spin=0.5)
    models[name].add_exchange(glc.neighbours(cell), 1)
    data[name] = series(models[name], order, arithmetic="rational")

# One more order for the square lattice, in floating point.
data["square, order 14"] = series(models["square"], 14)

# Honeycomb lattice, in floating point. Without the field C reaches one more order.
cell = glc.unit_cell([sqrt(3)/2, 3/2], [-sqrt(3)/2, 3/2], coordinates="fractional")
cell.add_site([0, 0])
cell.add_site([1/3, 1/3])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
calc = glc.high_temperature(model, order=16, symmetry=True, limits={"max_clusters": 90_000_000})
data["honeycomb"] = {"C": calc.run(threads=8).heat_capacity().coefficients,
                     "chi": series(model, 15)["chi"]}

# Two exchanges. The coefficient of βⁿ is a polynomial in them, fixed by enough pairs of values.
# The limits with one exchange are the lattices above.

# Square lattice with J1 between first neighbours and J2 between second neighbours.
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
data["J1-J2 square"] = []
for J1, J2 in [(1, 3), (1, -3), (3, 2), (3, -2), (3, -1), (1, 4), (1, -4), (4, 1)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), J1)
    model.add_exchange(glc.neighbours(cell, shell=2), J2)
    data["J1-J2 square"].append({"J": [J1, J2], **series(model, 9, arithmetic="rational")})

# Triangular lattice with J = 1 on the bonds along two directions and J' along the third.
cell = glc.unit_cell(*triangular)
a = cell.add_site([0, 0])
data["J-J' triangle"] = []
for Jp in [1, -1, 1/2, -1/2, 7/8, -7/8, 1/4, -1/4, 2, -2]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, a, [1, 0], 1)
    model.add_exchange(a, a, [0, 1], 1)
    model.add_exchange(a, a, [1, -1], Jp)
    data["J-J' triangle"].append({"J": [1, Jp], **series(model, 12)})

with open("result.json", "w") as f:
    json.dump(data, f, default=str)  # exact coefficients as text
