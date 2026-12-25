"""Yang and Schmidt, EPL 94, 17004 (2011), arXiv:1009.0210, inset of Fig. 2(a).

Ising chain in a transverse field, Eq. (3), with Pauli matrices σ,
    H = -Σ_i (σᶻ_i + J σˣ_i σˣ_{i+1}).
Ground-state energy per site at zero temperature from open chains of up to 11 sites. The
contributions of the shorter chains are subtracted, as in Eq. (4).
"""
import json
import glc

couplings = [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1]

energy = []
for J in couplings:
    cell = glc.unit_cell([1])
    site = cell.add_site([0])
    # In terms of S = σ/2. The sign of the transverse field plays no role.
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])
    model.add_exchange(site, site, [1], [[-4*J, 0, 0], [0, 0, 0], [0, 0, 0]])
    # Diagonalize every chain in full.
    result = glc.nlce(model, order=11, ground_state=True, solver="ed").run()
    energy.append([result.energy.at_order(n)[0] for n in range(1, 12)])

with open("result.json", "w") as f:
    json.dump({"J": couplings, "energy": energy}, f)
