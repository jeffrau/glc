"""Bradley, Zhang, Oitmaa and Singh, arXiv:2303.03550 (2023), Fig. 12.

Triangular-lattice Heisenberg antiferromagnet with S = 1/2 in a field B of 7 T,
    H = J Σ_<ij> S_i·S_j - g μ_B B Σ_i Sᶻ_i.
Numerical linked cluster expansion in sites for <Sᶻ> per spin, through one and two sites.
"""
import csv
import json
import glc

mu_B = 9.2740100783e-24  # J/T
k_B = 1.380649e-23       # J/K
B = 7                    # tesla

# Evaluate at the temperatures (K) read from the figure.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

data = {}
for J in (5, 10, 15):  # kelvin
    for g in (2.0, 2.1, 2.2):
        name = f"J{J}g{round(10*g)}"
        T = sorted({float(row["x"]) for row in reference if row["model"] == name})

        cell = glc.unit_cell([1, 0], [1/2, 3**0.5/2])
        cell.add_site([0, 0])
        model = glc.model(cell, spin=0.5, field=[0, 0, B*g*mu_B/k_B])
        model.add_exchange(glc.neighbours(cell), J)

        calc = glc.nlce(model, expansion=glc.sites(), order=2, temperatures=T)
        calc.add_expectation("Sz", glc.spin("z"))
        Sz = calc.run().expectation("Sz")
        data[name] = {"g": g, "T": T, "one site": Sz.at_order(1), "two sites": Sz.at_order(2)}

with open("result.json", "w") as f:
    json.dump(data, f)
