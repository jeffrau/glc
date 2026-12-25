"""Marquard, Proc. Phys. Soc. 92, 650 (1967), Appendix. Heisenberg exchange with axial anisotropy.

    H = -2 Σ_<ij> J_ij S_i·S_j - D Σ_k [(Sᶻ_k)² - S(S+1)/3],
each pair counted once. High-temperature series for the susceptibility along z and the
specific heat, to third order in β. The lattice enters the paper's formulas only through
Σ_j J_ij². Here it is a chain with nearest-neighbour exchange J = 1.
"""
import json
import glc

sx, sy, sz = glc.spin_components()

chain = glc.unit_cell([1])
a = chain.add_site([0])
# Two spins with one bond. They test the one term where the chain and the paper disagree.
pair = glc.unit_cell([1])
b, c = pair.add_site([0]), pair.add_site([1/2])
bonds = {"chain": chain.bond(a, a, [1]), "pair": pair.bond(b, c, [0])}

# The coefficient of βⁿ is a polynomial in D of degree n at most. Five values of D fix it.
runs = [("chain", S, D) for S in (0.5, 1, 1.5, 2) for D in (-2, -1, 0, 1, 2)]
runs += [("pair", 1, D) for D in (-2, -1, 1, 2)]

data = []
for lattice, S, D in runs:
    cell = {"chain": chain, "pair": pair}[lattice]
    model = glc.model(cell, spin=S)
    model.add_exchange(bonds[lattice], -2)
    for site in cell.sites:
        model.set_onsite(site, -D*(sz**2 - S*(S+1)/3))
    # The order counts two powers of β that belong to the field: 5 gives Tχ through β³.
    calc = glc.high_temperature(model, order=5)
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run()
    data.append({"lattice": lattice, "S": S, "D": D,
                 "chi": result.susceptibility("Sz").coefficients,
                 "C": result.heat_capacity().coefficients})

with open("result.json", "w") as f:
    json.dump(data, f)
