"""Hagymási et al., Appendix D, Fig. 8. Energy per spin on the pyrochlore lattice.

H = J Σ Sᵢ·Sⱼ over nearest neighbours, spin 1/2, J = 1. Use connected
clusters of up to seven whole tetrahedra, with both orientations.
"""
import csv
import itertools
import json
import glc

# The four sites in an FCC cell form one tetrahedron. The second shares site 0.
cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
model = glc.model(cell, field=[0, 0, 0])
up = [model.add_spin(0.5, [0, 0, 0]), model.add_spin(0.5, [0.5, 0, 0]),
      model.add_spin(0.5, [0, 0.5, 0]), model.add_spin(0.5, [0, 0, 0.5])]
shifts = [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]
down = [site.at(shift) for site, shift in zip(up, shifts)]

for i, j in itertools.combinations(range(4), 2):
    delta = [b-a for a, b in zip(shifts[i], shifts[j])]
    model.add_exchange(up[i], up[j], [0, 0, 0], 1)
    model.add_exchange(up[i], up[j], delta, 1)

with open("temperatures.csv") as f:
    temperatures = [float(row["T"]) for row in csv.DictReader(f)]

# The largest cluster has 22 spins. Stream symmetry sectors one at a time.
calc = glc.nlce(model, expansion=glc.units([up, down]), temperatures=temperatures,
                order=7, arithmetic="double", limits={"nlce_plan_sectors": True,
                "nlce_sector_streaming": True, "max_local_workspace_bytes": 144 * 2**30})
result = calc.run(threads=3)
# The first contribution, order zero, is the isolated spin. Energy is per spin.
data = {"T": temperatures, "energy": result.energy.increments}
with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
