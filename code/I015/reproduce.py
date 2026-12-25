"""Fjærestad, Zheng, Singh, McKenzie and Coldea, Phys. Rev. B 75, 174447 (2007).

Model of Cs2CuCl4: spin-1/2 antiferromagnet on the triangular lattice with exchange J
on horizontal bonds and J' on diagonal ones, and a Dzyaloshinskii-Moriya term D on the
diagonal bonds, Eqs. (1) and (3). The spins order in a spiral in the xz plane, turning
by q along the diagonal bonds and by 2q along the horizontal ones. In axes that turn
with them the state is a ferromagnet, and a bond with turning angle a is, Eqs. (5)-(7),
    J Sʸ_i Sʸ_j + (J cos a - D sin a) (Sˣ_i Sˣ_j + Sᶻ_i Sᶻ_j)
                + (J sin a + D cos a) (Sᶻ_i Sˣ_j - Sˣ_i Sᶻ_j).
The unperturbed part is the SᶻSᶻ exchange and a field, -t Σ_i (Sᶻ_i - 1/2). The rest,
with +t, is multiplied by λ, so the field drops out at λ = 1, Eqs. (8)-(10).

Magnon hopping amplitudes through λ⁸ in units of J' (Table I in the journal,
Table II in the preprint).
"""
import json
from math import cos, sin, sqrt
import glc

J, Jp, D = 2.92, 1, 0.16  # Jp is J'
q, t = 1.64, 4

cell = glc.unit_cell([1/2, sqrt(3)/2], [1/2, -sqrt(3)/2])
site = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
for bond, a, j, d in [([1, 1], 2*q, J, 0), ([1, 0], q, Jp, D), ([0, 1], q, Jp, D)]:
    c, s = j*cos(a) - d*sin(a), j*sin(a) + d*cos(a)
    model.add_exchange(site, site, bond, [[c, 0, -s], [0, j, 0], [s, 0, c]])

calc = glc.ising(model, axes=[[0, 0, 1]], order=8, auxiliary_field=t,
                 algorithm="sites", symmetry=True)
calc.add_excitations()
hopping = [[r[:2], [c.real for c in series]]
           for (_, _, r), series in calc.run(threads=8).hopping.items()]

with open("result.json", "w") as f:
    json.dump({"hopping": hopping}, f)
