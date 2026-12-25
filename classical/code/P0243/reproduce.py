"""Ditzian, J. Phys. C 5, L250 (1972).

Ashkin-Teller model with ε₁ = ε₂. Each site of the square lattice has two signs, S and σ, and
    -H/kT = Σ_<ij> [K (S_i S_j + σ_i σ_j) + λ S_i S_j σ_i σ_j].
This gives the susceptibility of σ at zero field, Σ_j <σ_0 σ_j>, through seventh order in K at
fixed x = λ/K. The coefficient of Kⁿ is a polynomial of degree n in x, so x = -5, ..., 4 is
enough to find them all.
"""
import json
import numpy as np
import glc

S = np.diag([1, 1, -1, -1])
sigma = np.diag([1, -1, 1, -1])
# Four states per site with equal weight. All results are per site.
site_states = glc.local_space(np.zeros((4, 4)), {"s": S, "t": sigma, "st": S*sigma},
                              physical_spins=1)

cell = glc.unit_cell([1, 0], [0, 1])
site = cell.add_site([0, 0])
bonds = glc.neighbours(cell)

data = {}
for x in range(-5, 5):
    model = glc.model(cell, sites={site: site_states})
    model.add_product(bonds, "s", "s", -1)
    model.add_product(bonds, "t", "t", -1)
    model.add_product(bonds, "st", "st", -x)
    # The order counts two powers of 1/kT that belong to the field.
    calc = glc.high_temperature(model, order=9, symmetry=True)
    calc.add_observable("sigma", glc.operator(site, "t"))
    chi = calc.run(threads=8).susceptibility("sigma").coefficients
    data[x] = chi[1:]

with open("result.json", "w") as f:
    json.dump(data, f)
