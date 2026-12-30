"""Zheng Weihong, Phys. Rev. B 55, 12267 (1997), cond-mat/9701214, Tables I-IV.

Spin-1/2 Heisenberg antiferromagnet on two square layers α = 1, 2, one above the other, Eq. (1),
    H = J1 Σ_α Σ_<ij> S_{α,i}·S_{α,j} + J2 Σ_i S_{1,i}·S_{2,i},  y = J2/J1.
Three expansions:
    Table I            in 1/y about isolated interlayer dimers
    Tables II and III  in x about the Néel state, where x multiplies the exchange of Sˣ and Sʸ
    Table IV           in 1/T, for any ratio J1/J2
"""
import json
from math import pi
import glc

data = {}

# Tables II and III, with J1 = 1. The lattice constant is 1 and the layers are drawn 1/2
# apart. The Néel state doubles the cell: A points up and B down in layer 1, and the
# opposite in layer 2.
cell = glc.unit_cell([1, 1, 0], [1, -1, 0], [0, 0, 2], dimension=2)
A1, B1 = cell.add_site([0, 0, 0]), cell.add_site([1, 0, 0])
A2, B2 = cell.add_site([0, 0, 1/2]), cell.add_site([1, 0, 1/2])
neel = [1, -1, -1, 1]

for i, y in enumerate([0.5, 1, 1.5, 2.5]):
    model = glc.model(cell, spin=0.5)
    for A, B in [(A1, B1), (A2, B2)]:
        for shift in [[0, 0], [-1, -1], [0, -1], [-1, 0]]:
            model.add_exchange(A, B, shift, 1)
    model.add_exchange(A1, A2, [0, 0], y)
    model.add_exchange(B1, B2, [0, 0], y)
    axes = [[0, 0, s] for s in neel]

    # Counting clusters by their sites gives far fewer than by their bonds, the default here. Both
    # calculations still need more than 100,000 clusters.
    calc = glc.ising(model, order=10, axes=axes, algorithm="sites", symmetry=True,
                     limits={"max_clusters": 8_000_000})
    calc.add_observable("M", glc.spin("z", weights=neel))
    calc.add_excitations()
    result = calc.run(threads=8)

    # Hopping of a flipped spin between A1 and the site at (x, y) in either layer (0 or 1).
    hopping = []
    for (site, other, (u, v, _)), series in result.hopping.items():
        if site == 0:
            on_B, layer = other % 2, other // 2
            hopping.append([u + v + on_B, u - v, layer, [c.real for c in series]])

    # Response to a uniform field along x.
    calc = glc.ising(model, order=9, axes=axes, algorithm="sites",
                     limits={"max_clusters": 8_000_000})
    calc.add_static_response(glc.spin("x"))
    chi_perp = calc.run(threads=8).static_response().susceptibility

    data[f"bilayer_{i}"] = {"energy": result.energy.coefficients,
                            "M": result.expectation("M").coefficients,
                            "hopping": hopping, "chi_perp": chi_perp.coefficients}

# Tables I and IV, with J2 = 1 and one site per layer in the cell.
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 2], dimension=2)
top, bottom = cell.add_site([0, 0, 0]), cell.add_site([0, 0, 1/2])

def bilayer(J1):
    model = glc.model(cell, spin=0.5)
    for site in (top, bottom):
        model.add_exchange(site, site, [1, 0], J1)
        model.add_exchange(site, site, [0, 1], J1)
    model.add_exchange(top, bottom, [0, 0], 1)
    return model

# Table I. The exchange between dimers is multiplied by 1/y. There are over 100,000 clusters. max_clusters
# adds a count limit to the workspace budget.
calc = glc.local_product(bilayer(1), blocks=[[top, bottom]], order=11,
                         limits={"max_clusters": 5_000_000})
calc.add_excitations()
# Response to a field that alternates between the layers and, with k = (π, π), in the plane.
calc.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=[1/2, 1/2])
result = calc.run(threads=8)
# Energy of the triplet at (π, π), and its second derivative along kx.
triplet, = result.branches([1/2, 1/2], direction=[1/(2*pi), 0])
data["dimer_bilayer_1"] = {"energy": result.energy.coefficients,
                           "chi": result.static_response().susceptibility.coefficients,
                           "gap": triplet.energy.coefficients,
                           "curvature": triplet.curvature.coefficients}

# Table IV. The coefficient of βⁿ is a polynomial in J1 of degree n. Eleven values of J1 fix
# it through n = 10, the last power of the heat capacity. The susceptibility stops at n = 9
# and needs ten of them. Its order counts two powers of β for the field, which makes 11.
data["grid_layer"] = []
for J1 in [0, 1, -1, 0.5, -0.5, 0.875, -0.875, 0.25, -0.25, 0.75, -0.75]:
    # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(bilayer(J1), order=10 if J1 == -0.75 else 11, symmetry=True,
                                limits={"max_clusters": 1_500_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    chi = result.susceptibility("Sz").coefficients
    data["grid_layer"].append({"J1": J1, "C": result.heat_capacity().coefficients,
                               "Tchi": chi[1:]})  # χ starts at β.

with open("result.json", "w") as f:
    json.dump(data, f)
