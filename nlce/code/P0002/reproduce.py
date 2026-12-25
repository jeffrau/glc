"""Rigol, Bryant and Singh, Phys. Rev. E 75, 061119 (2007). The t-J model at one electron per site.

On the square lattice, Eq. (1),
    H = -t Σ_<ij>s P (c†_is c_js + h.c.) P + J Σ_<ij> (S_i·S_j - n_i n_j/4),
where P forbids two electrons on a site. With one electron on every site nothing can hop, and
H is the S = 1/2 Heisenberg antiferromagnet minus the constant J/4 per bond, which changes neither
the entropy, the heat capacity nor the susceptibility and is left out here. Energies and
temperatures are in units of J.

Numerical linked cluster expansion in all connected clusters of up to 13 sites, as in the paper.
"""
import csv
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# Evaluate at the temperatures T/J read from the figures.
with open("reference.csv") as f:
    T = sorted({float(row["temperature"]) for row in csv.DictReader(f)})

# Double precision is enough here, and faster for the many clusters of 13 spins. There are
# more of them than the default limit of 100,000.
calc = glc.nlce(model, expansion=glc.sites(), order=13, temperatures=T,
                arithmetic="double", limits={"max_clusters": 4_000_000})
calc.add_observable("Sz", glc.spin("z"))
result = calc.run(threads=8)

# Values per site, summed through 1, 2, ..., 13 sites.
data = {"T": T,
        "log Z": result.log_partition().values,
        "energy": result.energy.values,
        "heat capacity": result.heat_capacity().values,
        "chi": result.susceptibility("Sz").values}  # <(Σ Sᶻ)²>/NT
with open("result.json", "w") as f:
    json.dump(data, f)
