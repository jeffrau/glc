"""Thompson and Singh, Phys. Rev. E 99, 032129 (2019), Figs. 1, 4 and 5(a).

Transverse-field Ising ferromagnet on the square lattice at T = 0, Eqs. (6) and (11) with every
site occupied,
    H = J Σ_<ij> σᶻ_i σᶻ_j + h Σ_i σˣ_i + h_L Σ_i σᶻ_i,  J = -1,
with Pauli matrices σ = 2S. Numerical linked cluster expansions, per site, for
    S = Σ_ij (<σᶻ_i σᶻ_j> - <σᶻ_i><σᶻ_j>),  Eq. (5), at h_L = 0,
    χ = -∂²E₀/∂h_L²,                        Eq. (7), at h_L = 0,
    M = <σᶻ_i>,                             Eq. (9).
A cluster with an empty site falls apart and has no weight, Eq. (4). Dilution therefore only
changes how the orders are added up, which compare.py does.
"""
import csv
import json
import numpy as np
import glc

sz = [0, 0, 2]  # σᶻ = 2Sᶻ

# Calculate at the fields read from the figures, to the highest order plotted at each.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

data = {}
for setting in dict.fromkeys(row["setting"] for row in reference):
    rows = [row for row in reference if row["setting"] == setting]
    order = max(int(row["power"]) for row in rows)
    figure, h_L = rows[0]["observable"], 0
    if figure.startswith("f1"):  # χ and S against h, in clusters of up to n bonds
        h, scheme = float(rows[0]["x"]), glc.bonds()
    else:                        # in clusters of up to n sites, with h in the label
        h, scheme = float(figure.split("_h")[1].replace("_", ".")), glc.sites()
    if figure.startswith("f5a"):
        h_L = float(rows[0]["x"])

    model = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[-2*h, 0, -2*h_L])  # GLC has -field·S.
    a = model.add_spin(0.5)
    for direction in ([1, 0], [0, 1]):
        model.add_exchange(a, a, direction, (-np.outer(sz, sz)).tolist())
    # Diagonalize the clusters completely. For ten sites an iteration for the lowest state does not
    # always converge.
    # Use double precision for the larger susceptibility clusters, through nine and ten bonds.
    upper = figure.startswith("f1b") and order > 8
    calc = glc.nlce(model, expansion=scheme, order=order, ground_state=True, solver="ed",
                    arithmetic="double" if upper else "floating")
    calc.add_expectation("M", glc.spin(sz))
    if figure.startswith("f5a"):
        values = calc.run(threads=8).expectation("M")
    elif figure.startswith("f1b"):
        calc.add_susceptibility("M")
        values = calc.run(threads=1 if upper else 8).susceptibility("M")
    else:
        calc.add_covariances(momenta=[[0, 0]])
        values = calc.run(threads=8).variance("M", momentum=[0, 0])
    # The contribution of each order, from 0 bonds or from 1 site.
    data[setting] = [term[0] for term in values.increments]

with open("result.json", "w") as f:
    json.dump(data, f)
