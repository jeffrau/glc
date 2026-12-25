"""Ferer and Wortis, Phys. Rev. B 6, 3426 (1972), Table XIV.

Ising ferromagnet in a magnetic field on the three cubic lattices, Eq. (1.1),
    -H/kT = K Σ_<ij> σ_i σ_j + h Σ_i σ_i,  σ = ±1.
High-temperature series for ln Z per site in powers of K and h. The second derivative with
respect to h is the correlation function summed over all distances,
    ∂²(ln Z)/∂h² = Σ_r (<σ_0 σ_r> - <σ_0><σ_r>).
"""
import json
import glc
import glc.experimental as ex

# Primitive vectors, and the highest total power of K and h. The table goes to K¹², and in the
# terms h² and h⁴ to K⁹ (sc and bcc) or K⁸ (fcc). The derivatives need two more powers of h.
lattices = {
    "sc": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 9 + 4 + 2),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], 9 + 4 + 2),
    "fcc": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], 8 + 4 + 2),
}

data = {}
for name, (vectors, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    calc = ex.renormalized_high_temperature(model, order=order, field_order=6, arithmetic="rational")
    calc.add_observable("σ", glc.spin("z"))
    result = calc.run(threads=8)
    # ∂ʲ(ln Z)/∂hʲ at h = 0 as a series in K. The first j powers of 1/T belong to the field.
    data[name] = {j: [str(c) for c in result.field_derivative("σ", j).coefficients[j:]] for j in (2, 4, 6)}

with open("result.json", "w") as f:
    json.dump(data, f)
