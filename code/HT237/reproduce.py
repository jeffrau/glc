"""Rojas, de Souza and Thomaz, J. Math. Phys. 43, 1390 (2002). Spin-1/2 XXZ chain in a field.

    H = (1/2) Σ_j (σˣ_j σˣ_{j+1} + σʸ_j σʸ_{j+1} + Δ σᶻ_j σᶻ_{j+1} - 2h σᶻ_j),  Eq. (38),
with Pauli matrices. Eq. (46) gives the free energy per site W = -(log Z)/β through β³. The
series of log Z through β⁴ is calculated for twelve pairs of Δ and h.
"""
import json
import glc

data = {}
for Delta in [0, 0.5, -1, 1.5]:
    for h in [0, 0.25, 0.75]:
        # With σ = 2S, H = 2 Σ_j (SˣSˣ + SʸSʸ + Δ SᶻSᶻ - h Sᶻ). GLC has -field·S.
        model = glc.model(glc.unit_cell([1]))
        model.add_spin(0.5, [0], field=[0, 0, 2*h])
        model.add_exchange(glc.neighbours(model.cell), [[2, 0, 0], [0, 2, 0], [0, 0, 2*Delta]])
        result = glc.high_temperature(model, order=4).run()
        data[f"Delta={Delta},h={h}"] = result.log_partition().coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
