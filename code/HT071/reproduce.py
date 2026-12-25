"""Lindner and Auerbach, Phys. Rev. B 81, 054512 (2010), Table I. Hard-core bosons.

Square lattice at half filling. With S⁺ creating a boson and J = 1, Eq. (5) without a field is
    H = -2J Σ_<ij> (S⁺_i S⁻_j + h.c.) = -4J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j).
The current for unit charge on N sites, Eq. (6), is
    Jx = (4J/√N) Σ_r (Sˣ_r Sʸ_{r+x} - Sʸ_r Sˣ_{r+x}).
Its moments at infinite temperature are Tr(Jx Lᵏ Jx)/Tr(1), with L A = [H, A], through k = 6.
"""
import json
import glc

J = 1
cell = glc.unit_cell([1, 0], [0, 1])
site = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-4*J, 0, 0], [0, -4*J, 0], [0, 0, 0]])

# The moments are per site, which takes care of the two factors 1/√N.
along_x = cell.bond(site, site, [1, 0])
current = glc.bond_operator(along_x, [[0, 4*J, 0], [-4*J, 0, 0], [0, 0, 0]])

calc = glc.frequency_moments(model, order=6)
calc.add_observable("Jx", current)
moments = calc.run().frequency_moments("Jx", momentum=[0, 0])

with open("result.json", "w") as f:
    json.dump([m.real for m in moments], f)
