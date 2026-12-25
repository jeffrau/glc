"""Derzhko, Krupnitska, Lisnyi and Strečka, EPL 112, 37002 (2015), arXiv:1510.06185.
Diamond chain of spins 1/2, Eqs. (1) and (2),

    H = Σ_k { I [(μᶻ_k + μᶻ_{k+1}) Sᶻ_k + δ (μˣ_k + μˣ_{k+1}) Sˣ_k + δ (μʸ_k + μʸ_{k+1}) Sʸ_k]
              + J s_{k,1}·s_{k,2} - h (μᶻ_k + Sᶻ_k) },   S_k = s_{k,1} + s_{k,2}.
Expansion of the ground-state energy in δ about the Ising limit, for I > J > 0 and a weak field.

The total spin of every vertical pair is conserved. In the ground state it is 1, so S_k is a
spin 1 here and J only adds the constant J/4 per cell, which is left out.
"""
import json
import glc

I = 1
h = 0.125  # selects the state with S up and μ down, Eq. (10)

model = glc.model(field=[0, 0, h])
S, mu = model.add_spin(1, [0]), model.add_spin(1/2, [1/2])
for neighbour in (0, -1):
    model.add_exchange(S, mu, [neighbour], I)

# The Ising part of the exchange is unperturbed. The transverse part is multiplied by δ.
calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=2)
result = calc.run()

with open("result.json", "w") as f:
    json.dump({"field": h, "energy": result.energy_per_cell.coefficients}, f)
