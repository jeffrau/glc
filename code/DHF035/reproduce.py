"""Hamer, Oitmaa and Zheng, Phys. Rev. B 74, 174428 (2006), Table I.

Transverse Ising model on the triangular lattice, with nearest neighbours <ij> and Pauli matrices σ:
  disordered phase, Eq. (20)   H = Σ_i (1 - σᶻ_i) - λ Σ_<ij> σˣ_i σˣ_j,  expanded in λ
  ordered phase, Eq. (21)      H = Σ_<ij> (1 - σᶻ_i σᶻ_j) - x Σ_i σˣ_i,  expanded in x = 1/λ
Energy E(k) of one flipped spin in both phases. In the disordered phase also its spectral weights
S_1p^xx(k) and S_1p^yy(k), the part of the structure factor of S = σ/2 that comes from states with
one flipped spin.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
cell.add_site([0, 0])
bonds = glc.neighbours(cell)

# The paper's k = (0, 0), (4π/3, 0) and (π, π/√3), in units of the reciprocal lattice vectors.
momenta = [[0, 0], [2/3, 1/3], [1/2, 1/2]]

# With σ = 2S, a field on σ is twice as large on S and an exchange four times. The constants 1 in H
# do not change E(k) and are left out.

# Disordered phase. Both spectral weights reach order 10 of 12.
model = glc.model(cell, spin=0.5, field=[0, 0, 2])
model.add_exchange(bonds, [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
# The energy expansion needs no spin probes.
calc = glc.ising(model, axes=[[0,0,1]], order=12, algorithm="abstract_graphs", symmetry=True)
calc.add_excitations()
spectrum = calc.run(threads=9)

calc = glc.high_field(model, order=10, symmetry=True, limits={"max_clusters": 1_000_000})
calc.add_excitations(momenta=momenta)
calc.add_dynamical_structure_factor({"x": glc.spin("x"), "y": glc.spin("y")})
result = calc.run(threads=8)
data = {"disordered": {
    "E": [spectrum.band_series(k).coefficients for k in momenta],
    "Sxx": [result.one_particle_weight("x", momentum=k).coefficients for k in momenta],
    "Syy": [result.one_particle_weight("y", momentum=k).coefficients for k in momenta]}}

# Ordered phase. GLC expands in the transverse field, so x is set to one.
model = glc.model(cell, spin=0.5, field=[2, 0, 0])
model.add_exchange(bonds, [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
# Each power of x flips one site, so the clusters are sets of sites with all the bonds between them.
# Sets of up to nine sites contribute, 8469 that no lattice symmetry relates, as in the paper.
calc = glc.ising(model, axes=[[0, 0, 1]], order=16, algorithm="sites", symmetry=True)
calc.add_excitations()
result = calc.run()
data["ordered"] = {"E": [result.band_series(k).coefficients for k in momenta]}

with open("result.json", "w") as f:
    json.dump(data, f)
