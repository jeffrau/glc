"""Müller, Lohmann, Richter, Menchyshyn and Derzhko, Phys. Rev. B 96, 174419 (2017).

Heisenberg ferromagnet on the pyrochlore lattice,
    H = J Σ_<ij> S_i·S_j,  J = -1,  spin 1/2.
High-temperature series through order 11 in β = 1/T for the uniform susceptibility and
the heat capacity per spin, continued to lower temperature by [5/6] Padé approximants.
"""
import json
import glc

cell = glc.unit_cell([0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0], coordinates="fractional")
for r in [[0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]]:
    cell.add_site(r)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), -1)

# Order 12 gives the susceptibility through β¹¹. There are over 100,000 clusters. max_clusters adds a count
# limit to the workspace budget.
calc = glc.high_temperature(model, order=12, symmetry=True, limits={"max_clusters": 25_000_000})
calc.add_observable("Sz", glc.spin("z"))
result = calc.run(threads=8)

data = {}
for name, series in [("susceptibility", result.susceptibility("Sz")),
                     ("heat capacity", result.heat_capacity())]:
    pade = series.pade(5, 6)
    data[name] = {"series": series.coefficients,
                  "numerator": pade.numerator, "denominator": pade.denominator}

with open("result.json", "w") as f:
    json.dump(data, f)
