"""Butera and Comi, Phys. Rev. B 47, 11969 (1993), Tables I–VI.

Planar rotators (two-component unit vectors) on the square lattice, Eq. (1),
    H = -Σ_<xy> s(x)·s(y),  each bond counted once.
High-temperature series in powers of β = 1/kT.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_spin(2))
model.add_exchange(glc.neighbours(cell), -1)

# Free energy and susceptibility. The order counts two powers of β that belong to the field, so 22 gives the
# susceptibility through β²⁰, the last order in the tables. There are over 100,000 clusters. max_clusters
# adds a count limit to the workspace budget.
calc = ex.renormalized_high_temperature(model, order=22, arithmetic="rational",
                                        limits={"max_clusters": 2_000_000})
calc.add_observable("Sx", glc.spin("x"))
thermal = calc.run(threads=8)

# Correlations <Sˣ(0) Sˣ(x)> for every x, through β¹⁰. The tables go to β²⁰. Order 10 has more than 100,000
# clusters and is allowed 9 GB of memory.
calc = glc.high_temperature(model, order=10, symmetry=True,
                            limits={"max_clusters": 4_000_000, "max_support_workspace_bytes": 9 << 30})
calc.add_static_structure_factor({"Sx": glc.spin("x")})
pairs = calc.run(threads=3).connected_correlations("Sx", "Sx")

data = {
    "log Z": [str(c) for c in thermal.log_partition().coefficients],
    "T chi": [str(c) for c in thermal.susceptibility("Sx").coefficients[1:]],
    "correlations": [[r, [c.real for c in series]] for r, series in pairs.items()],
}

with open("result.json", "w") as f:
    json.dump(data, f)
