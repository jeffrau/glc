"""Hellmund and Janke, Phys. Rev. B 74, 144201 (2006), Table III. Bond-diluted Ising model, Eqs. (1) and (3).

    H = -Σ_<ij> J_ij s_i s_j,  s = ±1,  on the simple cubic lattice,
where each J_ij is J0 with probability q and 0 otherwise. The paper expands the susceptibility,
averaged over the disorder, in powers of q and v = tanh(βJ0).

In a linked cluster expansion that grows by bonds, a cluster contributes nothing when one of its
bonds is missing. The average over the disorder therefore multiplies a cluster of m bonds by qᵐ.
So the qᵐ term is the sum over clusters of m bonds in the model without disorder.
"""
import json
import numpy as np
import glc

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])

# Contributions at several v of both signs, small enough to separate the powers of v afterwards.
v = np.linspace(0, 0.35, 25)[1:]
data = {"v": [], "T chi": {m: [] for m in range(9)}}  # T chi[m] is the sum over clusters of m bonds
for sign in (1, -1):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4*sign]])  # s = 2 Sᶻ
    betas = np.arctanh(v)
    calc = glc.nlce(model, expansion=glc.bonds(), order=8, betas=betas.tolist())
    calc.add_observable("s", glc.spin([0, 0, 2]))
    chi = calc.run(threads=8).susceptibility("s")
    data["v"] += (sign*v).tolist()
    for m, contribution in zip(chi.orders, chi.increments):
        data["T chi"][m] += [c.real/beta for c, beta in zip(contribution, betas)]

with open("result.json", "w") as f:
    json.dump(data, f)
