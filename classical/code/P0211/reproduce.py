"""Oitmaa, J. Phys. A 18, 365 (1985), Appendix, Tables 1 and 2. The ANNNI model.

Ising model on the simple cubic and square lattices with an additional second-neighbour
coupling J2 along one axis, z,
    H = -J0 Σ_<ij> σ_i σ_j - J2 Σ_i σ_i σ_{i+2z},  σ = ±1,  λ = J2/J0,  K = J0/kT.
(The tables take J1 = J0 for the nearest-neighbour coupling along z.)
High-temperature series in K for χ(q) = Σ_j <σ_0 σ_j> exp(2πi q z_j).
"""
import json
from fractions import Fraction
import glc

# λ and q for each column of the table.
columns = {
    "cubic": [("1", 0), ("-0.2", 0), ("-0.25", 0), ("-0.3", 0.07), ("-0.4", 0.13), ("-0.8", 0.20)],
    "square": [("1", 0), ("-0.2", 0), ("-0.3", 0), ("-0.4", 0), ("-0.6", 0.18), ("-1.0", 0.22)],
}
# Lattice vectors and the highest order compared. The paper goes to K¹¹. The last axis is z.
lattices = {
    "cubic": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 7),
    "square": ([[1, 0], [0, 1]], 8),
}
data = []
for lattice, (vectors, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    site = cell.add_site([0]*len(vectors))
    z = vectors[-1]
    for ratio, q in columns[lattice]:
        lam = Fraction(ratio)
        model = glc.model(cell, spin=1/2)
        # σ = 2Sᶻ, so that σ_i σ_j = 4 Sᶻ_i Sᶻ_j.
        model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
        model.add_exchange(site, site, [2*n for n in z],
                           [[0, 0, 0], [0, 0, 0], [0, 0, -4*lam]])

        # Rational arithmetic, because the tables have twelve digits.
        calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs",
                                    arithmetic="rational")
        calc.add_static_structure_factor({"σ": glc.spin([0, 0, 2])})
        chi = calc.run(threads=8).variance("σ", momentum=[q*n for n in z])
        data.append([str(c) for c in chi.coefficients])

with open("result.json", "w") as f:
    json.dump(data, f)
