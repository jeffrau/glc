"""Röchner, Balents and Schmidt, Phys. Rev. B 94, 201111(R) (2016), Eqs. (4) and (5).

Transverse-field Ising model on the pyrochlore lattice, Eq. (1), with Pauli matrices σ,
    H = J Σ_<ij> σᶻ_i σᶻ_j - h Σ_i σˣ_i.
Series in x = J/2h about the state polarized by the field. Ground-state energy per site and
excitation energies at k = 0, in units of 2h, through x⁹. The paper goes to x¹¹.
"""
import json
import glc

# The four corners of a tetrahedron on the face-centred cubic lattice.
cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
for corner in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    cell.add_site(corner)

# The field points along the paper's x axis, which is z here, and the paper's z axis is x.
# With S = σ/2, H/2h has a field of 1 and an exchange of 4x. GLC expands in the exchange,
# so x is set to one.
model = glc.model(cell, spin=0.5, field=[0, 0, 1])
model.add_exchange(glc.neighbours(cell), [[4, 0, 0], [0, 0, 0], [0, 0, 0]])

# At x = 0 every spin points along the field, which gives the axes of the four sites.
# The clusters are sets of sites. Lattice symmetry reduces three million of them to 67,000.
calc = glc.ising(model, axes=[[0, 0, 1]]*4, order=9, algorithm="sites", symmetry=True)
calc.add_excitations()
result = calc.run(threads=8)

bands, = result.band_branches([[0, 0, 0]])
data = {"energy": result.energy.coefficients,
        "excitations": [{"degeneracy": branch["multiplicity"], "energy": branch["energy"]}
                        for branch in bands["branches"]]}
with open("result.json", "w") as f:
    json.dump(data, f)
