import json, glc
outputs = {}
"""Dimerized and frustrated chain. Set J⊥=1 and scale all weak links together."""


data = []
cases = [(1,0), (0,1), (1,.5), (1,.25)]
for weak, nnn in cases:
    m = glc.model()
    a, b = m.add_spin(.5, [0]), m.add_spin(.5, [.5])
    m.add_exchange(a, b, [0], 1)
    m.add_exchange(b, a, [1], weak)
    for site in (a, b):
        m.add_exchange(site, site, [1], nnn)
    calc = glc.local_product(m, blocks=[[a,b]], order=2)
    calc.add_excitations()
    r = calc.run(threads=1)
    data.append([weak, nnn, r.band_branches([[0], [.25], [.5]])])

outputs["base"] = data

"""Dimerized and frustrated chain. Set J⊥=1 and scale all weak links together."""


data = []
weak, nnn = 1, .5
m = glc.model()
a, b = m.add_spin(.5, [0]), m.add_spin(.5, [.5])
m.add_exchange(a, b, [0], 1)
m.add_exchange(b, a, [1], weak)
second = [bond.reversed() for bond in glc.neighbours(m.cell, shell=2)]
m.add_exchange(second, nnn)
calc = glc.local_product(m, blocks=[[a, b]], order=2)
q = [[j/8] for j in range(9)]
calc.add_two_particle(momenta=q)
calc.add_dynamical_structure_factor({"z":glc.spin("z")})
r = calc.run(threads=1)
for k in q:
    a=r.one_particle_weight("z",momentum=k).coefficients
    p,=r.pair_bound_series([k],cutoff=8,mesh=20,flavor_exchange="antisymmetric")
    b,=[v for v in p["shells"][0]["poles"] if v["status"]=="bound"]
    assert b["tensor_order"] >= 2 and b["multiplicity"] == 3
    data.append([k[0], a, b["tensor"][2][0][0][0]])

outputs["weights"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
