"""Triplet dispersion in CuGeO3: Perturbative analysis"""
import json
from itertools import product

import glc

# Reconstruct the corrected CuGeO₃ hopping coefficients on two coupling grids.
data = {}
cell = glc.unit_cell([1, 0], [0, 1])
s = [cell.add_site([0, 0]) for _ in range(2)]

def plane(lam, mu, a, b, order, full=False):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(s[0], s[1], [0, 0], 1)  # Strong intradimer bond.
    for shift, left, coupling, frustration in [
        ([1, -1], 1, lam, (1-a)/2), ([1, 0], 1, mu, (1-b)/2), ([0, 1], 0, mu, (1-b)/2),
    ]:
        if coupling:
            model.add_exchange(s[left], s[1-left], shift, coupling)
            if frustration:
                for site in s:
                    model.add_exchange(site, site, shift, coupling * frustration)
    # Two independent controls keep every basis state and disable graph reuse.
    limits = dict(compact_states=False, selection_rules=False,
                  split_components=False, local_graphs=False) if full else {}
    calc = glc.local_product(model, blocks=[s], order=order, limits=limits)
    calc.add_excitations()
    return calc.run(threads=3).to_dict()

# Recover the hopping polynomials twice, first at fixed λ and then at fixed μ.
for fixed, ratios, nodes in [
    ("lambda", [-1, -0.5, 0.5, 1], [-1, 0, 0.5, 1]),
    ("mu", [-0.75, -0.25, 0.25, 0.75], [-0.5, 0, 0.25, 0.75]),
]:
    for i, j, k in product(range(4), repeat=3):
        lam, mu = (1, ratios[i]) if fixed == "lambda" else (ratios[i], 1)
        a, b = nodes[j], nodes[k]
        data[f"{fixed}_{i}{j}{k}"] = plane(lam, mu, a, b, 4 if a == b == 0 else 3)
    data[fixed + "_zero"] = plane(int(fixed == "lambda"), int(fixed == "mu"), 0, 0, 4)
data["mixed"] = plane(1, 0.375, 0.75, -0.25, 3, full=True)
data["dimer"] = plane(1, 0.375, 0, 0, 4, full=True)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
