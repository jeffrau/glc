"""Powalski, Coester, Moessner and Schmidt, Phys. Rev. B 87, 054404 (2013).

Ising model in a transverse field on the triangular and kagome lattices, Eq. (1), with
Pauli matrices σ and antiferromagnetic J > 0,
    H = J Σ_<ij> σᶻ_i σᶻ_j + h Σ_i σˣ_i.
Energy of a single spin flip in units of 2h, expanded in x = J/(2h) about the state polarized
by the field. The paper goes to x¹¹ on the triangular and x¹³ on the kagome lattice.
The kagome calculation stops at order 12.
"""
import json
from math import sqrt
import glc

# The spin axes are turned, σˣ → -σᶻ and σᶻ → σˣ. With S = σ/2 and energies in units of 2h,
#     H/(2h) = -Σ_i Sᶻ_i + 4x Σ_<ij> Sˣ_i Sˣ_j.
# A field B enters as -B·S. GLC expands in the exchange, so x is set to one.
exchange = [[4, 0, 0], [0, 0, 0], [0, 0, 0]]

lattices = {"triangular": [[0, 0]], "kagome": [[0, 0], [1/2, 0], [0, 1/2]]}
orders = {"triangular": 11, "kagome": 12}

data = {}
for name, sites in lattices.items():
    cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
    for position in sites:
        cell.add_site(position)
    if name == "triangular":
        # With a field of 2 and ferromagnetic exchange the AF gap is E(−2x)/2.
        model = glc.model(cell, spin=0.5, field=[0, 0, 2])
        model.add_exchange(glc.neighbours(cell), [[-4,0,0], [0,0,0], [0,0,0]])
        calc = glc.ising(model, axes=[[0,0,1]], order=orders[name], symmetry=True)
        calc.add_excitations()
        e = calc.run(threads=6).band_series([2/3, 1/3]).coefficients
        data[name] = [[a*(-2)**n/2 for n, a in enumerate(e)]]
        continue
    model = glc.model(cell, spin=0.5, field=[0, 0, 1])
    model.add_exchange(glc.neighbours(cell), exchange)

    calc = glc.high_field(model, order=orders[name], symmetry=True,
                          limits={"max_clusters": 4_000_000})
    calc.add_excitations()
    result = calc.run(threads=8)

    # On both lattices the minimum is at (k₁, k₂) = ±(2π/3, -2π/3). Kagome has three bands.
    branches = result.branches([1/3, -1/3])
    data[name] = [branch["energy"] for branch in branches]

with open("result.json", "w") as f:
    json.dump(data, f)
