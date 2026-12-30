"""Hutak, Krokhmalskii, Derzhko and Richter, Eur. Phys. J. B 96, 50 (2023), arXiv:2304.09682.

Spin-1/2 sawtooth chain with two sites per cell, 1 on the base line and 2 at the tips,
    H = Σ_j [J1 S_{j,1}·S_{j+1,1} + J2 (S_{j,1}·S_{j,2} + S_{j,2}·S_{j+1,1})].
Eq. (2.1) has J1 = J2 = 1 and Appendix B general couplings. Heat capacity and uniform
susceptibility per site, exactly through β¹³.
"""
import json
import glc

# With J1 = 1 the coefficients are polynomials in J2 of degree 13 at most. The 14 values
# of J2 fix them.
data = {}
for J2 in range(-7, 7):
    cell = glc.unit_cell([1])
    base, tip = cell.add_site([0]), cell.add_site([0.5])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(base, base, [1], 1)
    if J2:
        model.add_exchange(base, tip, [0], J2)
        model.add_exchange(tip, base, [1], J2)
    # The order counts two powers of β that belong to the field, so 14 gives χ through β¹³. There are over
    # 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=14, symmetry=True, arithmetic="rational",
                                limits={"max_clusters": 1_500_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    data[J2] = {"c": result.heat_capacity().coefficients_text,
                "chi_zz": result.susceptibility("Sz").coefficients_text}

with open("result.json", "w") as f:
    json.dump(data, f)
