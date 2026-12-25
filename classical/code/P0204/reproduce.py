"""Plischke and Oitmaa, Phys. Rev. B 19, 487 (1979), Tables I and II.

Ising model with ferromagnetic first and antiferromagnetic second neighbours, Eq. (1),
    H = -J1 Σ_<ij> σ_i σ_j + J2 Σ_[ij] σ_i σ_j,  σ = ±1,  K = J2/kT.
High-temperature series in K, at fixed J1/J2, for the staggered susceptibility
    χ_st = (1/N) Σ_ij q_i q_j <σ_i σ_j>,  q = ±1,
of the bcc lattice (Table I) and the square lattice (Table II).
"""
import json
from fractions import Fraction
import glc
import glc.experimental as ex

data = {"bcc": {}, "square": {}}

# The bcc lattice in units of half the cubic lattice constant. The four sites are the sublattices
# 1, 2, 3 and 4 of Fig. 1, each of them an fcc lattice. The order parameter is Eq. (3).
# The paper lets i run over sublattice 1 only. The other three give the same by symmetry.
cell = glc.unit_cell([2, 2, 0], [2, 0, 2], [0, 2, 2])
for position in ([0, 0, 0], [1, 1, 1], [2, 0, 0], [3, 1, 1]):
    cell.add_site(position)
q = [1, 1, -1, -1]

for J1 in ("1/2", "1", "3/2"):  # in units of J2
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), f"-{J1}")
    model.add_exchange(glc.neighbours(cell, shell=2), 1)
    # The order counts two powers of 1/T that belong to the field, so 8 gives χ_st
    # through K⁶. The paper goes to K⁹.
    calc = ex.renormalized_high_temperature(model, order=8, arithmetic="rational")
    calc.add_observable("staggered", glc.spin("z", weights=q))
    chi = calc.run(threads=8).susceptibility("staggered").coefficients
    data["bcc"][J1] = [str(c) for c in chi[1:]]

# On the square lattice q = (-1)ˣ. In terms of the spins q_i σ_i the staggered field is uniform
# and the bonds with odd Δx change sign: the horizontal first neighbours and all the diagonals.
cell = glc.unit_cell([1, 0], [0, 1])
site = cell.add_site([0, 0])

for J1 in (2, 4, 5):  # in units of J2/5, for J1/J2 = 0.4, 0.8 and 1
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(site, site, [1, 0], J1)
    model.add_exchange(site, site, [0, 1], -J1)
    model.add_exchange(glc.neighbours(cell, shell=2), -5)
    calc = ex.renormalized_high_temperature(model, order=11, arithmetic="rational")
    calc.add_observable("staggered", glc.spin("z"))
    chi = calc.run(threads=8).susceptibility("staggered").coefficients
    # In these units 1/T is K/5.
    data["square"][str(J1/5)] = [str(Fraction(c)/5**n) for n, c in enumerate(chi[1:])]

with open("result.json", "w") as f:
    json.dump(data, f)
