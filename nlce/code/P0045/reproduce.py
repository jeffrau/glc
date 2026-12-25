"""Benton, Phys. Rev. Lett. 121, 037203 (2018), Fig. 2(b). A model of Pr2Zr2O7.

Ising model on the pyrochlore lattice in a random transverse field, Eqs. (2), (4) and (5),
    H = J Σ_<ij> σᶻ_i σᶻ_j - Σ_i h_i σˣ_i,  p(h) = (2Γ/π)/(Γ² + h²) for h ≥ 0, Eq. (18),
with Pauli matrices σ = 2S. The moment μ_eff σᶻ_i points along the local [111] axis. Numerical
linked cluster expansion for the susceptibility along [100], through clusters of two tetrahedra.

The random fields are drawn for 128 spins and repeat periodically. No cluster is large enough to
contain the same field twice, so the sum over the positions of a cluster is also an average over
the random fields.
"""
import csv
import json
from itertools import product
import numpy as np
import glc

J, Gamma = 0.02, 0.2    # meV
k_B = 0.08617333262145  # meV/K

# Evaluate at the temperatures (K) read from the figure.
with open("reference.csv") as f:
    T = [float(row["x"]) for row in csv.DictReader(f)]

# 4 × 4 × 2 primitive cells of four spins.
size = np.array([4, 4, 2])
cell = glc.unit_cell(*(np.diag(size) @ [[0, 1, 1], [1, 0, 1], [1, 1, 0]]).tolist(),
                     coordinates="fractional")
corners = np.array([[0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]])
spins = [cell.add_site(((np.array(origin) + corner)/size).tolist())
         for origin in product(range(4), range(4), range(2)) for corner in corners]
bonds = glc.neighbours(cell)
# Component along [100] of the local axis of each spin.
z_100 = np.tile(np.array([1, 1, -1, -1])/np.sqrt(3), 32)

# 16 independent sets of 128 fields. In a set, one field falls in each of 128 intervals of equal
# probability, which reduces the noise.
rng = np.random.default_rng(450002)
data = []
for _ in range(16):
    u = (rng.permutation(128) + rng.random(128))/128  # uniform between 0 and 1
    h = Gamma*np.tan(np.pi*u/2)                       # distributed as p(h)

    model = glc.model(cell, spin=0.5)
    for spin, field in zip(spins, h):
        model.set_field(spin, [2*field, 0, 0])
    model.add_exchange(bonds, np.diag([0, 0, 4*J]).tolist())
    calc = glc.nlce(model, expansion=glc.simplices(4, bonds=bonds), order=2,
                    temperatures=[k_B*t for t in T], arithmetic="double")
    calc.add_expectation("M", glc.spin([0, 0, 2], weights=z_100.tolist()))
    calc.add_susceptibility("M")
    data.append(calc.run(threads=8).susceptibility("M").at_order(2))

with open("result.json", "w") as f:
    json.dump(data, f)  # meV⁻¹ per spin, for each set of fields at each temperature
