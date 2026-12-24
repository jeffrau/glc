"""Spin-one square antiferromagnet with easy-axis anisotropy D = 1."""
import json
import glc

sx, sy, sz = glc.spin_components()
cell = glc.unit_cell([1, 1], [-1, 1], coordinates="cartesian")
a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
axes = [[0, 0, 1], [0, 0, -1]]  # Néel reference
# Gamma, (pi,0), (pi/2,pi/2) and (pi/3,pi/3) in the doubled cell.
q = [[0, 0], [0.5, -0.5], [0.5, 0], [1/3, 0]]

data = {}
# Positive vertices in Fig. 2 and extra points bracketing crossings.
ratios = {n/40 for n in range(1,81)} | {.18,.19,.62,.74}
for j in sorted(ratios):
    model = glc.model(cell, spin=1)
    for site in (a, b):
        model.set_onsite(site, -sz**2)
    model.add_exchange(glc.neighbours(cell), j)

    # One step from ±1 to 0 gives the transverse magnon.
    t = glc.ising(model, axes=axes, order=4, algorithm="sites", symmetry=True)
    t.add_excitations(momenta=q)
    transverse = t.run(threads=6)

    # A full reversal costs 2J on each of four bonds in the Ising limit.
    l = glc.ising(model, axes=axes, order=4, symmetry=True)
    l.add_isolated_pair(bare_energy=8*j, momenta=q)
    longitudinal = l.run(threads=6)
    data[j] = dict(transverse=transverse.band_branches(q), longitudinal=longitudinal.to_dict())

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
