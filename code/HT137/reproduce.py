"""Das, Mandal, Choudhury and Ghosh, Phys. Rev. B 38, 4716 (1988). Layered antiferromagnet, S = 5/2.

Eq. (1) without its field term is
    H = -2 J1 [Σ_xy S_i·S_j + R Σ_z S_i·S_j],  J1 < 0,
on the simple cubic lattice, with nearest neighbours in the xy planes and along z.
|J1| = 1, so a bond contributes 2 S·S in the plane and 2R S·S along z.
Zero-field susceptibility per spin in powers of β, for the four values of R in Fig. 1.
"""
import json
import glc

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
site = cell.add_site([0, 0, 0])

data = {}
for R in [-0.4, 0, 0.4, 1]:
    model = glc.model(cell, spin=2.5)
    model.add_exchange(site, site, [1, 0, 0], 2)
    model.add_exchange(site, site, [0, 1, 0], 2)
    if R:
        model.add_exchange(site, site, [0, 0, 1], 2*R)
    # The field takes two of the seven powers of β. The paper has five powers of J1.
    calc = glc.high_temperature(model, order=7, symmetry=True)
    calc.add_observable("z", glc.spin("z"))
    # reference.csv names the curves by 5R, which is an integer.
    data[round(5*R)] = calc.run().susceptibility("z").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
