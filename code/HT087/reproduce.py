"""Domb and Wood, Proc. Phys. Soc. 86, 1 (1965), Tables 1 and 2. Spin-1/2 Heisenberg ferromagnet.

    H = -(J/2) Σ_<ij> σ_i·σ_j - mH Σ_i σᶻ_i,
with σ the Pauli matrices. High-temperature series in K = J/2kT on four lattices, for ln Z per
site at zero field and for the susceptibility, through order nine (eight and seven on fcc).
Eqs. (1) and (14) have J in place of J/2, but every series in the paper belongs to J/2. With
z neighbours the susceptibility starts as 1 + zJ/2kT in Table 2, and J would give 1 + zJ/kT.
"""
import json
import glc

fcc = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
# Primitive vectors, positions of the spins in units of them, and the highest order of χ.
lattices = {
    "diamond": (fcc, [[0, 0, 0], [1/4, 1/4, 1/4]], 9),
    "sc":      ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 0]], 9),
    "bcc":     ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], [[0, 0, 0]], 9),
    "fcc":     (fcc, [[0, 0, 0]], 7),
}
data = {}
for name, (vectors, positions, order) in lattices.items():
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    for r in positions:
        cell.add_site(r)
    model = glc.model(cell, spin=0.5)
    # With J = 2, K is 1/kT and the exchange is -σ_i·σ_j = -4 S_i·S_j.
    model.add_exchange(glc.neighbours(cell), -4)
    # GLC's order counts two more powers of 1/kT that belong to the field.
    calc = glc.high_temperature(model, order=order+2, arithmetic="rational", algorithm="abstract_graphs")
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run()
    data[name] = {"ln Z": result.log_partition().coefficients_text,
                  "chi": result.susceptibility("Sz").coefficients_text}

with open("result.json", "w") as f:
    json.dump(data, f)
