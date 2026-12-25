"""Rogiers and Dekeyser, Phys. Lett. A 46, 206 (1973). Spin-1/2 XY model on the fcc lattice in a field.

    ℋ = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j) - H Σ_i Sᶻ_i,  J = 1.
The paper writes σ for these spin-1/2 operators.
High-temperature series in K = βJ at fixed h = H/J for the energy per spin, through K⁸ at
h = 0 and K⁷ otherwise, and for the fluctuation of the transverse spin, through K⁵.
The paper has ln Z through K⁹, which is the energy through K⁸, and the fluctuation through K⁷.
"""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])

data = {}
for h in [0, 1, -1, 2]:
    model = glc.model(cell, spin=0.5, field=[0, 0, h])
    model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

    # Order n in ln Z gives the energy through Kⁿ⁻¹.
    # Both calculations have more than the default limit of 100,000 clusters.
    calc = glc.high_temperature(model, order=9 if h == 0 else 8, symmetry=True,
                                arithmetic="rational", limits={"max_clusters": 2_000_000})
    energy = calc.run(threads=8).energy

    # Variance of Σ_i 2Sˣ_i per spin.
    calc = glc.high_temperature(model, order=5, limits={"max_clusters": 2_000_000})
    calc.add_static_structure_factor({"2Sx": glc.spin([2, 0, 0])})
    fluctuation = calc.run(threads=8).variance("2Sx")

    data[h] = {"energy": energy.coefficients_text, "Y": fluctuation.coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
