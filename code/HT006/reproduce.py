"""Furusaki et al., Phys. Rev. B 52, 15930 (1995), Tables I-IV. Random-exchange chains.

    H = Σ_i J_i S_i·S_{i+1},  J = 1,
where J_i is -J (ferromagnetic) with probability p and +J with probability 1 - p, Eq. (1.2).
Series in β for the energy and uniform susceptibility per spin, for S = 1/2 and 1. The tables
are polynomials in p, evaluated here at p = 0, 1/2 and 1.
"""
import json
import glc

def expand(model, order):
    calc = glc.high_temperature(model, order=order)
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run()
    return {"energy": result.energy.coefficients,
            "susceptibility": result.susceptibility("Sz").coefficients}

data = {}

# p = 0 (J = 1) and p = 1 (J = -1). The number in "chain_" is 2S.
for name, S, J, order in [("heisenberg_chain", 1/2, 1, 15), ("chain_1_-1", 1/2, -1, 12),
                          ("chain_2_1", 1, 1, 9), ("chain_2_-1", 1, -1, 9)]:
    cell = glc.unit_cell([1])
    cell.add_site([0])
    model = glc.model(cell, spin=S)
    model.add_exchange(glc.neighbours(cell), J)
    data[name] = expand(model, order)

# p = 1/2. In this periodic sequence of antiferromagnetic (A) and ferromagnetic (F) bonds
# each of the 32 strings of five bonds occurs once. No term through β⁶ involves more than
# five neighbouring bonds, so the average over the 32 sites is the average over disorder.
bonds = "AAAAAFFFFFAFFFAAFFAFAFFAAAFAFAAF"
for name, S in [("random_chain_1", 1/2), ("random_chain_2", 1)]:
    cell = glc.unit_cell([32])
    sites = [cell.add_site([i]) for i in range(32)]
    model = glc.model(cell, spin=S)
    for i, bond in enumerate(bonds):
        model.add_exchange(sites[i], sites[(i+1) % 32], [(i+1)//32], 1 if bond == "A" else -1)
    data[name] = expand(model, 7)

with open("result.json", "w") as f:
    json.dump(data, f)
