"""Papanicolaou, Orendáčová and Orendáč, Phys. Rev. B 56, 8786 (1997). Spin-1 chain, Eq. (2.1),

    H = Σ_n [D (Sᶻ_n)² ± J S_n·S_{n+1} + gμ_B H Sᶻ_n],
with J > 0, + for an antiferromagnet and - for a ferromagnet. Above saturation every spin has
Sᶻ = -1. Two excitations are followed to third order in ρ = J/D: the magnon ε_k, where one spin
has Sᶻ = 0, and the single-ion bound state E_k, where one spin has Sᶻ = +1. Energies are in
units of D.
"""
import json
import glc

Sx, Sy, Sz = glc.spin_components()
momenta = [[i/7] for i in range(7)]  # k/2π. Seven fix the coefficients of cos(lk) for l ≤ 3.

data = {"momenta": [q[0] for q in momenta]}
# The fields h = gμ_B H/D are those of Figs. 4 and 9, where ρ = 0.1.
for name, exchange, h in [("FM", -1, 1.5), ("AFM", 1, 1.9)]:
    cell = glc.unit_cell([1])
    site = cell.add_site([0])
    model = glc.model(cell, spin=1, field=[0, 0, -h])  # GLC writes the field as -h·S
    model.set_onsite(site, Sz**2)
    model.add_exchange(site, site, [1], exchange)

    calc = glc.high_field(model, order=3)
    calc.add_excitations(levels="all")
    # The two branches at each momentum, lowest first.
    bands = [[branch["energy"] for branch in point["branches"]]
             for point in calc.run().band_branches(momenta)]
    data[name] = {"magnon": [magnon for magnon, bound in bands],
                  "bound": [bound for magnon, bound in bands]}

with open("result.json", "w") as f:
    json.dump(data, f)
