"""Khatami, Singh and Rigol, Phys. Rev. B 84, 224411 (2011), Fig. 2(d-f).

Kagome antiferromagnet, S = 1/2, with the pinwheel pattern of strong bonds in Fig. 1,
    H = Σ_<ij> J_α S_i·S_j,  J1 = 1 on the strong bonds and J2 = J3 = J4 = λ = 0.5.
The numerical linked cluster expansion of the Appendix is built from strong bonds (dimers).
Order n has n dimers, joined only through triangles that are complete. This script solves
all clusters of up to six dimers, and compare.py adds them up.
"""
import csv
import json
import glc

lam = 0.5
J = {1: 1, 2: lam, 3: lam, 4: lam}  # by bond type in Fig. 1

# The clusters of Fig. 6, continued to six dimers: 1, 1, 2, 3, 7 and 14 of them, Table I.
# A bond is [spin, spin, type].
with open("clusters.json") as f:
    clusters = json.load(f)

# Evaluate at the temperatures read from the figure.
with open("reference.csv") as f:
    T = sorted({float(row["x"]) for row in csv.DictReader(f)})

data = {"T": T}
for name, cluster in clusters.items():
    n = 2*cluster["dimers"]
    cell = glc.unit_cell([1])
    spins = [cell.add_site([i/n]) for i in range(n)]
    model = glc.model(cell, spin=0.5)
    for i, j, kind in cluster["bonds"]:
        model.add_exchange(spins[i], spins[j], [0], J[kind])
    # First order in cells is the open cluster by itself.
    calc = glc.nlce(model, expansion=glc.cells(), order=1, temperatures=T)
    calc.add_observable("z", glc.spin("z"))
    result = calc.run()
    data[name] = {"heat_capacity": result.heat_capacity(per="cell").at_order(1),
                  "entropy": result.entropy(per="cell").at_order(1),
                  "chi_z": result.susceptibility("z", per="cell").at_order(1)}

with open("result.json", "w") as f:
    json.dump(data, f)
