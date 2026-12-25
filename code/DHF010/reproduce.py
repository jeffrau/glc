"""Powalski, Coester, Moessner and Schmidt, Phys. Rev. B 87, 054404 (2013).

Ising model in a transverse field on the triangular and kagome lattices, Eq. (1), with
Pauli matrices σ and antiferromagnetic J > 0,
    H = J Σ_<ij> σᶻ_i σᶻ_j + h Σ_i σˣ_i.
Energy of a single spin flip in units of 2h, expanded in x = J/(2h) about the state polarized
by the field. The paper goes to x¹¹ on the triangular and x¹³ on the kagome lattice.
Here the series stop one order earlier.
"""
import json
from math import sqrt
import glc

# The spin axes are turned, σˣ → -σᶻ and σᶻ → σˣ. With S = σ/2 and energies in units of 2h,
#     H/(2h) = -Σ_i Sᶻ_i + 4x Σ_<ij> Sˣ_i Sˣ_j.
# A field B enters as -B·S. GLC expands in the exchange, so x is set to one.
exchange = [[4, 0, 0], [0, 0, 0], [0, 0, 0]]

lattices = {"triangular": [[0, 0]], "kagome": [[0, 0], [1/2, 0], [0, 1/2]]}
orders = {"triangular": 10, "kagome": 12}

data = {}
for name, sites in lattices.items():
    cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
    for position in sites:
        cell.add_site(position)
    model = glc.model(cell, spin=0.5, field=[0, 0, 1])
    model.add_exchange(glc.neighbours(cell), exchange)

    # On both lattices more than 100,000 clusters, the default limit, differ by symmetry.
    calc = glc.high_field(model, order=orders[name], symmetry=True,
                          limits={"max_clusters": 4_000_000})
    calc.add_excitations()
    result = calc.run(threads=8)

    # On both lattices the minimum is at (k₁, k₂) = ±(2π/3, -2π/3). Kagome has three bands.
    branches = result.branches([1/3, -1/3])
    data[name] = [branch["energy"] for branch in branches]

with open("result.json", "w") as f:
    json.dump(data, f)
