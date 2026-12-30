"""Butera, Comi and Guttmann, Phys. Rev. B 48, 13987 (1993), Tables I–IV.

Plane rotators (two-component unit vectors) on the simple cubic lattice,
    H = -Σ_<ij> S_i·S_j.
The series are in powers of β = 1/kT.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_spin(2))
model.add_exchange(glc.neighbours(cell), -1)

# Free energy and susceptibility, exactly. The order counts two powers of β that
# belong to the field, so 19 gives the susceptibility through β^17.
calc = ex.renormalized_high_temperature(model, order=19, arithmetic="rational")
calc.add_observable("Sx", glc.spin("x"))
thermal = calc.run(threads=8)

# Correlations <Sˣ_0 Sˣ_r> for every r, through β^8. The paper goes to β^17. There are over 100,000
# clusters. max_clusters adds a count limit to the workspace budget.
calc = glc.high_temperature(model, order=8, symmetry=True,
                            limits={"max_clusters": 4_000_000})
calc.add_static_structure_factor({"Sx": glc.spin("x")})
pairs = calc.run(threads=8).connected_correlations("Sx", "Sx")

data = {
    "log Z": [str(c) for c in thermal.log_partition().coefficients],
    "T chi": [str(c) for c in thermal.susceptibility("Sx").coefficients[1:]],
    "correlations": [[r, [c.real for c in series]] for r, series in pairs.items()],
}

with open("result.json", "w") as f:
    json.dump(data, f)
