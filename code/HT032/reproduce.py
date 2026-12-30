"""Derzhko et al., Phys. Rev. B 101, 174426 (2020), Appendix B. Spin-1/2 pyrochlore antiferromagnet.

    H = J Σ_<ij> S_i·S_j,  J = 1.
High-temperature series per spin for the specific heat c and the uniform susceptibility χ, with
exact fractions as coefficients. The paper prints both through β¹³.
"""
import json
import glc

cell = glc.unit_cell([0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0], coordinates="fractional")
for position in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    cell.add_site(position)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# Order 11 gives c through β¹¹. It gives χ through β¹⁰, because the order counts two powers of β that belong
# to the field. There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
calc = glc.high_temperature(model, order=11, symmetry=True, arithmetic="rational",
                            limits={"max_clusters": 4_000_000})
calc.add_observable("Sz", glc.spin("z"))
result = calc.run(threads=8)

with open("result.json", "w") as f:
    json.dump({"C": result.heat_capacity().coefficients,
               "chi": result.susceptibility("Sz").coefficients}, f, default=str)  # fractions as text
