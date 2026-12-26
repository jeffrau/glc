"""Gu and Shen, Phys. Lett. A 251, 150 (1999). Two-leg spin-1/2 ladder, Eqs. (2)-(4) and (10),

    H = J0 Σ_i S_{1,i}·S_{2,i} + J Σ_i Σ_{r=1,2} S_{r,i}·S_{r,i+1} - h Σ_i (S^z_{1,i} + S^z_{2,i}),
where i counts the rungs. The rungs and the field are treated exactly at each temperature and the
series is in powers of the leg exchange J, through J³. J0 and the Boltzmann constant are 1.
"""
import json
import glc

def ladder(field, temperatures):
    cell = glc.unit_cell([1])
    leg1, leg2 = cell.add_site([0]), cell.add_site([0])
    spin = glc.spin_site(0.5, g=1, field=[0, 0, field])
    model = glc.model(cell, sites={leg1: spin, leg2: spin})
    model.add_exchange(leg1, leg2, [0], 1)
    model.add_exchange(leg1, leg1, [1], 1)
    model.add_exchange(leg2, leg2, [1], 1)
    # The rungs are the unperturbed blocks. Order n is the coefficient of J^n.
    calc = glc.experimental.strong_coupling(model, blocks=[[leg1, leg2]], order=3, temperatures=temperatures)
    calc.add_observable("Sz", glc.spin("z"))
    return calc.run()

# Eqs. (A.1)-(A.4), the partition function in a field
data = {"formula temperatures": [0.1, 0.4, 1]}
data["log Z"] = {h: ladder(h, data["formula temperatures"]).log_partition().coefficients for h in (0, 0.5, 0.9)}

# Eqs. (12), (14) and (15) and Figs. 1-3, without a field
data["temperatures"] = [n/20 for n in range(1, 41)]
result = ladder(0, data["temperatures"])
data["energy"] = result.energy(per="cell").coefficients       # per rung
data["C"] = result.heat_capacity(per="site").coefficients
data["χ"] = result.susceptibility("Sz", per="site").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
