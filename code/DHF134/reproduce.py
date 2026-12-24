import json, glc
outputs = {}
"""Three critical fields of the trimerized chain. The strong dimer has J₁ = 1."""


trimer = glc.block()
a, b, c = [trimer.add_spin(0.5, [x]) for x in (0, 1/3, 2/3)]
trimer.add_exchange(a, b, 1)
trimer.add_exchange(b, c, 1, part="v")

data = []
for h in (.25, .75, 2.25):  # Down and up from the plateau, then down from saturation.
    model = glc.model(field=[0, 0, h])
    site = model.add_site(trimer)
    model.add_exchange(site[c], site[a], [1], 1)
    calc = glc.local_product(model, order=2)
    calc.add_excitations()
    r = calc.run(threads=1)
    data.append(r.band_branches([[0], [.25], [.5]]))

outputs["base"] = data

"""Expand in J₂ at fixed βJ₁ using connected one- and two-cell traces."""
import glc, json

betas = [.25, .5, 1, 1.5, 2, 3, 4, 6, 8]
data = []
for j in [0, -.002, -.001, -.0005, -.00025, .00025, .0005, .001, .002]:
    model = glc.model()
    a, b, c = [model.add_spin(.5, [x/3]) for x in range(3)]
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, c, [0], j)
    model.add_exchange(c, a, [1], j)
    calc = glc.nlce(model, expansion=glc.cells(), order=2, betas=betas)
    calc.add_observable("z", glc.moment([0, 0, 1]))
    r = calc.run(threads=1)
    data.append([j, r.susceptibility("z").at_order(2), r.heat_capacity(per="cell").at_order(2)])

outputs["thermal"] = [betas, data]

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
