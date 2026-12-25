"""Singh, Fleury, Lyons and Sulewski, Phys. Rev. Lett. 62, 2736 (1989). Raman scattering
from the spin-1/2 antiferromagnet on the square lattice,
    H = J Σ_<ij> [Sᶻ_i Sᶻ_j + x (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)],  Eq. (1),
with J = 1, expanded in x about the Néel state.

The scattering operator of Eq. (2) is H_R = Σ_ij f_ij S_i·S_j, where f depends on the
direction of the bond:
    B1g: nearest neighbours, +1 along x and -1 along y,
    A1g: diagonal neighbours, +1 on both diagonals,
    B2g: diagonal neighbours, +1 on one diagonal and -1 on the other.
Moments ∫ ωⁿ I(ω) dω of the spectrum at T = 0, Eqs. (3) and (4), through n = 3 at order x⁶
for B1g, and through n = 2 at order x⁴ for A1g and B2g, as in the paper.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 1], [1, -1], coordinates="fractional")
a = cell.add_site([0, 0])
b = cell.add_site([1/2, 1/2])
# From a, the neighbours along +x, -x, +y and -y.
nearest = [cell.bond(a, b, shift) for shift in ([0, 0], [-1, -1], [0, -1], [-1, 0])]
# From each site, the neighbours along (1, 1) and (1, -1).
diagonal = [cell.bond(site, site, shift) for site in (a, b) for shift in ([1, 0], [0, 1])]
neel = [[0, 0, 1], [0, 0, -1]]

model = glc.model(cell, spin=0.5)
model.add_exchange(nearest, 1)
probes = {"B1g": glc.bond_operator(nearest, tensors=[1, 1, -1, -1])}
result = ex.frequency_moments(glc.ising(model, axes=neel, order=6, algorithm="sites"),
                              probes, powers=range(4), threads=8)
data = {"B1g": [result.frequency_moment("B1g", n, momentum=[0, 0]).coefficients
                for n in range(4)]}

# A probe has to sit on bonds of the model, so give the diagonals zero exchange.
model.add_exchange(diagonal, 0)
probes = {"A1g": glc.bond_operator(diagonal, tensors=[1, 1, 1, 1]),
          "B2g": glc.bond_operator(diagonal, tensors=[1, -1, 1, -1])}
result = ex.frequency_moments(glc.ising(model, axes=neel, order=4, algorithm="abstract_graphs"),
                              probes, powers=range(3), threads=8)
for name in probes:
    data[name] = [result.frequency_moment(name, n, momentum=[0, 0]).coefficients
                  for n in range(3)]

with open("result.json", "w") as f:
    json.dump(data, f)
