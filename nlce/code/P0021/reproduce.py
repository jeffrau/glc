"""Iyer, Srednicki and Rigol, Phys. Rev. E 91, 062142 (2015), Fig. 2(a,b).

Spinless fermions hopping on a chain at zero chemical potential, Eq. (41) with t = 1 and
V = V' = 0,
    H = -t Σ_i (c†_i c_{i+1} + h.c.).
The Jordan-Wigner map turns an open chain of fermions into spins 1/2 with
    H = -2t Σ_i (Sˣ_i Sˣ_{i+1} + Sʸ_i Sʸ_{i+1}).
Numerical linked cluster expansion for the energy per site at T = 0.2 and T = 1. Order n
contains the open chains of up to n sites.
"""
import json
import glc

t = 1
T = [0.2, 1.0]

cell = glc.unit_cell([1])
a = cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, a, [1], [[-2*t, 0, 0], [0, -2*t, 0], [0, 0, 0]])

# The figure is compared for l up to 14. Order 15 is for the remark on l in compare.py.
# Double precision is enough for the figure and faster for the long chains.
calc = glc.nlce(model, expansion=glc.sites(), order=15, temperatures=T, arithmetic="double")
result = calc.run(threads=8)

# Energy per site, summed through chains of 1 to 15 sites.
with open("result.json", "w") as f:
    json.dump({"T": T, "energy": result.energy.values}, f)
