"""Fukushima, Honecker, Wessel and Brenig, Phys. Rev. B 69, 174430 (2004). Mixed-spin chain.

Spins s and S alternate, with ferromagnetic exchange J = 1 and an anisotropy on S only,
    H = -J Σ_i (S_i·s_i + s_i·S_{i+1}) + D Σ_i (Sᶻ_i)² - h·Σ_i (G S_i + g s_i).
High-temperature series per cell (one s and one S) for the heat capacity at D = h = 0
through β¹¹, and for the susceptibility along x and z through β⁴.
"""
import json
import glc

J = 1
cell = glc.unit_cell([1])
s = cell.add_site([0])
S = cell.add_site([1/2])
bonds = glc.neighbours(cell)

# The coefficients are polynomials in s(s+1), S(S+1) and D. These values fix them.
spins = [1/2, 1, 3/2, 2, 5/2]
anisotropies = [-1, 0, 1, 2]

heat = []
for i, spin_s in enumerate(spins):
    for spin_S in spins[i:]:  # Exchanging s and S gives the same heat capacity.
        model = glc.model(cell, spin={s: spin_s, S: spin_S})
        model.add_exchange(bonds, -J)
        result = glc.high_temperature(model, order=11).run()
        heat.append({"s": spin_s, "S": spin_S, "C": result.heat_capacity(per="cell").coefficients})

Sz = glc.spin_components()[2]
susceptibility = []
for spin_s in spins[:3]:
    for spin_S in spins:
        for D in anisotropies:
            model = glc.model(cell, spin={s: spin_s, S: spin_S})
            model.add_exchange(bonds, -J)
            model.set_onsite(S, D * Sz**2)
            # Order 5 gives the susceptibility through β⁴.
            calc = glc.high_temperature(model, order=5)
            for axis in ["x", "z"]:
                calc.add_observable("s"+axis, glc.spin(axis, site=s))
                calc.add_observable("S"+axis, glc.spin(axis, site=S))
            result = calc.run()
            for axis in ["x", "z"]:
                chi = {a+b: result.susceptibility(a+axis, b+axis, per="cell").coefficients
                       for a, b in ["ss", "sS", "SS"]}
                susceptibility.append({"s": spin_s, "S": spin_S, "D": D, "axis": axis, "chi": chi})

with open("result.json", "w") as f:
    json.dump({"heat": heat, "susceptibility": susceptibility}, f)
