"""Wood and Dalton, J. Phys. C 5, 1675 (1972). Anisotropic Heisenberg ferromagnet of any spin S.

    H = -2J Σ_<ij> [Sᶻ_i Sᶻ_j + η (S⁺_i S⁻_j + S⁻_i S⁺_j)],  Eq. (2) without the field.
η = 0 is the Ising model and η = 1/2 the Heisenberg model. High-temperature series for the
susceptibility along z, per site, in β = 1/kT with J = μ = 1: the chain through β⁷ and the
square lattice through β⁶.
"""
import json
import glc

lattices = [("line", glc.unit_cell([1]), [0.5, 1, 1.5, 2, 2.5, 3], 7),
            ("square", glc.unit_cell([1, 0], [0, 1]), [0.5, 1, 1.5], 6)]

data = {}
for name, cell, spins, power in lattices:
    cell.add_site([0, 0, 0])
    for S in spins:
        for eta in [0, 0.125, 0.25, 0.375, 0.5]:
            Jxy = -4*eta  # S⁺_i S⁻_j + S⁻_i S⁺_j = 2 (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)
            model = glc.model(cell, spin=S)
            model.add_exchange(glc.neighbours(cell), [[Jxy, 0, 0], [0, Jxy, 0], [0, 0, -2]])
            # χ through βⁿ takes order n + 1, since χ enters ln Z as βχH²/2.
            calc = glc.high_temperature(model, order=power + 1, symmetry=True)
            calc.add_observable("Sz", glc.spin("z"))
            data[f"{name},{S},{eta}"] = calc.run().susceptibility("Sz").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
