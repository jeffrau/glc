"""Rojas, de Souza, Corrêa Silva and Thomaz, Phys. Rev. B 72, 172414 (2005), Eq. (3).

    H = Σ_i {J [(1 + δ) sˣ_i sˣ_{i+1} + (1 - δ) sʸ_i sʸ_{i+1} + Δ sᶻ_i sᶻ_{i+1}]
             - h sᶻ_i + D (sᶻ_i)²},
for the spin-S chain with J = 1. This is Eq. (2) with s⁺ and s⁻ written out. The paper rescales
the spin operators to unit length, s = S/√(S(S + 1)). Series in β for log Z per spin,
through β⁴. The field and the single-ion term are part of the Hamiltonian that is expanded.
"""
import json
import numpy as np
import glc

# S, δ, Δ, h, D
cases = [(0.5, 0.5, 0.75, 0.25, -0.5),
         (1, 0.5, 0.75, 0.25, -0.5),
         (1.5, 0.5, 0.75, 0.25, -0.5),
         (2, 0.5, 0.75, 0.25, -0.5),
         (1, -0.25, -1.5, 0.75, 1),
         (1.5, -0.25, -1.5, 0.75, 1)]

cell = glc.unit_cell([1])
site = cell.add_site([0])
data = {}
for i, (S, delta, Delta, h, D) in enumerate(cases):
    length = np.sqrt(S*(S + 1))
    model = glc.model(cell, spin=S)
    exchange = np.diag([1 + delta, 1 - delta, Delta]) / length**2
    model.add_exchange(glc.neighbours(cell), exchange.tolist())
    sz = np.diag(np.arange(S, -S - 1, -1)) / length  # basis Sᶻ = S, S - 1, ..., -S
    model.set_onsite(site, (D * sz @ sz - h * sz).tolist())
    result = glc.high_temperature(model, order=4).run()
    data[f"xyz_chain_{i}"] = result.log_partition().coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
