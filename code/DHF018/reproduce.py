"""Knetter, Schmidt and Uhrig, Eur. Phys. J. B 36, 525 (2003). Two-leg spin-1/2 ladder, Eq. (1),

    H = Σ_i [J⊥ S_{1,i}·S_{2,i} + J∥ (S_{1,i}·S_{1,i+1} + S_{2,i}·S_{2,i+1})],
where i counts the rungs and 1, 2 the legs. Ground-state energy in powers of x = J∥/J⊥
about isolated rungs, each in its singlet, with J⊥ = 1.
"""
import json
import glc

cell = glc.unit_cell([1])
leg1, leg2 = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(leg1, leg2, [0], 1)
model.add_exchange(leg1, leg1, [1], 1)
model.add_exchange(leg2, leg2, [1], 1)

# The rungs are the unperturbed blocks. The leg exchange is multiplied by x.
calc = glc.local_product(model, blocks=[[leg1, leg2]], order=14)
result = calc.run()

with open("result.json", "w") as f:
    json.dump({"energy": result.energy.coefficients}, f)
