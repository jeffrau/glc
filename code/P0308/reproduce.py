"""Gu, Yu and Shen, Phys. Rev. B 60, 3009 (1999). Spin-1/2 dimers in a field on a chain (the two-leg
ladder) and on the square lattice (the bilayer), Eq. (1),

    H = J0 Σ_i S_{1,i}·S_{2,i} + J Σ_<ij> (S_{1,i}·S_{1,j} + S_{2,i}·S_{2,j}) - h Σ_i (S^z_{1,i} + S^z_{2,i}).
The dimers and the field h = g μ_B H are treated exactly at each temperature and the series is in
powers of J, through J³. J0 and the Boltzmann constant are 1.
"""
import json
import glc

def dimers(lattice, field, temperatures):
    steps = {"ladder": [[1]], "bilayer": [[1, 0], [0, 1]]}[lattice]
    cell, origin = glc.unit_cell(*steps), [0]*len(steps)
    layer1, layer2 = cell.add_site(origin), cell.add_site(origin)
    spin = glc.spin_site(0.5, g=1, field=[0, 0, field])
    model = glc.model(cell, sites={layer1: spin, layer2: spin})
    model.add_exchange(layer1, layer2, origin, 1)
    for step in steps:
        model.add_exchange(layer1, layer1, step, 1)
        model.add_exchange(layer2, layer2, step, 1)
    # The dimers are the unperturbed blocks. Order n is the coefficient of J^n.
    calc = glc.experimental.strong_coupling(model, blocks=[[layer1, layer2]], order=3, temperatures=temperatures)
    calc.add_observable("Sz", glc.spin("z"))
    return calc.run()

# Eq. (6), the free energy per spin
data = {"formula temperatures": [0.1, 0.5, 1]}
data["free energy"] = {lattice: {h: dimers(lattice, h, data["formula temperatures"]).free_energy(per="site").coefficients
                                 for h in (0, 0.5, 0.83)} for lattice in ("ladder", "bilayer")}

# Figs. 1 and 3 have J0 = 13.26 K and g = 2.04. μ_B/k_B is 0.6717138 K/T.
J0, g_muB = 13.26, 2.04*0.6717138
def susceptibility(field, temperatures):
    return dimers("ladder", field, temperatures).susceptibility("Sz", per="site").coefficients
def heat_capacity(lattice, field, temperatures):
    return dimers(lattice, field, temperatures).heat_capacity(per="site").coefficients

data["fields"] = [n/2 for n in range(1, 16)]                       # T
data["Fig. 1"] = {T: [susceptibility(g_muB*H/J0, [T/J0]) for H in data["fields"]] for T in (1.7, 6)}
data["reduced temperatures"] = [0.03, 0.05, 0.08] + [n/20 for n in range(2, 13)] + [n/10 for n in range(7, 20)]
data["Fig. 2"] = {h: susceptibility(h, data["reduced temperatures"]) for h in (0, 0.5, 0.7, 0.8)}
data["temperatures"] = [n/2 for n in range(1, 16)]                 # K
data["Fig. 3"] = {H: heat_capacity("ladder", g_muB*H/J0, [T/J0 for T in data["temperatures"]])
                  for H in (0, 5, 6.6, 7.5)}
data["Fig. 4"] = {h: heat_capacity("bilayer", h, data["reduced temperatures"]) for h in (0.7, 0.8, 0.83)}

with open("result.json", "w") as f:
    json.dump(data, f)
