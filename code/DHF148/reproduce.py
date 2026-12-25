"""Mila and Schmidt, arXiv:1005.2495v1 (2010), Eq. (1.20). Spin-1/2 ladder in a field.

    H = J⊥ Σ_i S_{i,1}·S_{i,2} + J∥ Σ_i (S_{i,1}·S_{i+1,1} + S_{i,2}·S_{i+1,2}) - B Σ_i Sᶻ_i
Expansion to second order in x = J∥/J⊥ about isolated rungs, each in its singlet, with J⊥ = 1.
The triplet along the field is the lowest excited state and behaves as a hard-core boson.
GLC gives the energy and hopping of one boson, and the interaction of two.
"""
import json
import glc

B = 0.65  # Any field between 0 and 1 gives the same coefficients, apart from the energy 1 - B.

cell = glc.unit_cell([1])
leg1, leg2 = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5, field=[0, 0, B])
model.add_exchange(leg1, leg2, [0], 1)
model.add_exchange(leg1, leg1, [1], 1)
model.add_exchange(leg2, leg2, [1], 1)

# The rungs and the field are the unperturbed part. The leg exchange is multiplied by x.
calc = glc.local_product(model, blocks=[[leg1, leg2]], order=2)
calc.add_two_particle()  # two bosons, and also one
result = calc.run()

# Matrix elements of one boson between rungs 0 and d.
hopping = {d: result.hopping[0, 0, (d, 0, 0)] for d in (0, 1, 2)}
# What two bosons have in addition. pair[d] means bosons on rungs i and i + d.
#   V1, V2       energy of a pair at distance 1 or 2
#   correlated   bosons on i, i+1 -> i+1, i+2, a hop over the occupied rung i+1
pair = {d: (0, 0, (d, 0, 0)) for d in (1, 2)}
interaction = result.two_particle.interaction
extra = {"V1": interaction[pair[1], pair[1], (0, 0, 0)],
         "V2": interaction.get((pair[2], pair[2], (0, 0, 0)), [0, 0, 0]),
         "correlated": interaction[pair[1], pair[1], (1, 0, 0)]}

data = {"B": B, "hopping": {d: [c.real for c in series] for d, series in hopping.items()},
        "interaction": {name: [c.real for c in series] for name, series in extra.items()}}
with open("result.json", "w") as f:
    json.dump(data, f)
