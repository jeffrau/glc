"""Elstner and Singh, Phys. Rev. B 57, 7740 (1998). Square-lattice bilayer, Eq. (12),

    H = J⊥ Σ_i S_A,i·S_B,i + J∥ Σ_<i,j> (S_A,i·S_A,j + S_B,i·S_B,j),  spin 1/2,
with J⊥ = 1 and λ = J∥/J⊥. The paper expands χ and ln Z in λ through λ⁸ and keeps the full
dependence on temperature. GLC expands in β = 1/T. The coefficient of βᵐ in ln Z or χ is a
polynomial in λ of degree m at most, so twelve values of λ fix every coefficient through β¹¹.
"""
import json
import glc

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 2], dimension=2)
A, B = cell.add_site([0, 0, -1/2]), cell.add_site([0, 0, 1/2])

data = {"lambda": list(range(12)), "log_partition": [], "susceptibility": []}
for lam in data["lambda"]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(A, B, [0, 0], 1)
    for layer in (A, B):
        for shift in ([1, 0], [0, 1]):
            model.add_exchange(layer, layer, shift, lam)

    # Rational arithmetic, since the tables hold exact integers. There are 765,617 clusters
    # at this order, above the default limit of 100,000.
    calc = glc.high_temperature(model, order=11, arithmetic="rational", symmetry=True,
                                limits={"max_clusters": 1_000_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    # Per spin. The power β⁰ of ln Z leaves out ln 2.
    data["log_partition"].append(result.log_partition().coefficients_text)
    data["susceptibility"].append(result.susceptibility("Sz").coefficients_text)  # through β¹⁰

with open("result.json", "w") as f:
    json.dump(data, f)
