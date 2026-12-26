"""Smith et al., Phys. Rev. B 108, 054438 (2023). Ce2Zr2O7 in a field along [1, -1, 0].

Pseudospin 1/2 on the pyrochlore lattice, Eq. (2),
    H = Σ_<ij> [Jx Sˣ_i Sˣ_j + Jy Sʸ_i Sʸ_j + Jz Sᶻ_i Sᶻ_j]
        - g_z μ_B Σ_i (h·ẑ_i) (Sᶻ_i cosθ + Sˣ_i sinθ),
where ẑ_i is the local [111] axis and x, y, z are the paper's x̃, ỹ, z̃. Numerical linked
cluster expansion for the heat capacity, summed through clusters of four tetrahedra.
"""
import csv
import json
import numpy as np
import glc

k_B = 0.08617333262145  # meV/K
mu_B = 0.0578838180600  # meV/T

# Caption of Fig. 14: (Jx, Jy, Jz) in meV, g_z and θ/π, for the paper's best fit and the sets (1)
# to (4) of its Ref. [26].
parameters = {"best fit": ((0.063, 0.062, 0.011), 2.24, 0),
              "(1)": ((0.044, 0.087, 0.015), 2.4, 0), "(2)": ((0.039, 0.088, 0.02), 2.36, -0.03),
              "(3)": ((0.041, 0.081, 0.027), 2.27, 0.08), "(4)": ((0.069, 0.068, 0.013), 2.4, 0)}

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
spins = [cell.add_site(r) for r in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2])]
bonds = glc.neighbours(cell)
# Projection of the field direction on the local axes of the four spins.
z = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])/np.sqrt(3)
projection = z @ np.array([1, -1, 0])/np.sqrt(2)

# Each curve has a set of parameters, a field (T) and the temperatures (K) read from the figure.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

curves = dict.fromkeys((row["model"], row["parameters"], float(row["field"])) for row in reference)

data = {}
for name, label, h in curves:
    J, g_z, theta = parameters[label]
    T = sorted({float(row["x"]) for row in reference if row["model"] == name})

    model = glc.model(cell, spin=0.5)
    model.add_exchange(bonds, np.diag(J).tolist())
    for spin, p in zip(spins, projection):
        moment = np.array([np.sin(np.pi*theta), 0, np.cos(np.pi*theta)])
        model.set_field(spin, (g_z*mu_B*h*p*moment).tolist())
    # Double precision is much faster for the 8192 states of 13 spins.
    calc = glc.nlce(model, expansion=glc.simplices(4, bonds=bonds), order=4,
                    temperatures=[k_B*t for t in T], arithmetic="double")
    result = calc.run(threads=8)
    data[name] = {"T": T, "heat": result.heat_capacity().at_order(4)}  # k_B per spin

with open("result.json", "w") as f:
    json.dump(data, f)
