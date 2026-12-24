"""Two- and three-leg ladders. Approach the plateau edges from the gapped side."""
import json
import glc

q = [[0], [.25], [.5]]
data = {}
# A rung field isolates the desired doublet or quartet transition. J′ = 1.
for label, h in [("open_high", 1.75), ("open_up", 1.25), ("open_down", .25), ("triangle", 1.75)]:
    rung = glc.block()
    a, b, c = [rung.add_spin(0.5, [x]) for x in (0, 1/3, 2/3)]
    rung.add_exchange(a, b, 1)
    rung.add_exchange(b, c, 1)
    if label == "triangle":
        rung.add_exchange(c, a, 1)

    model = glc.model(field=[0, 0, h])
    site = model.add_site(rung)
    for leg in (a, b, c):
        model.add_exchange(site[leg], site[leg], [1], 1)
    calc = glc.local_product(model, order=2)
    calc.add_excitations()
    data[label] = calc.run(threads=1).band_branches(q)

# In Eq. (36) only one diagonal is present. Three directions separate J₁², J₁J₂ and J₂².
dimer = glc.block()
a, b = dimer.add_spin(0.5, [0]), dimer.add_spin(0.5, [.5])
dimer.add_exchange(a, b, 1)
for label, h in [("doublet_high", 1.25), ("doublet_low", .75)]:
    data[label] = []
    for j1, j2 in [(1, 0), (0, 1), (1, 1), (.5, .25)]:
        model = glc.model(field=[0, 0, h])
        site = model.add_site(dimer)
        model.add_exchange(site[a], site[b], [1], 2*j1)
        for leg in (a, b):
            model.add_exchange(site[leg], site[leg], [1], j2)
        calc = glc.local_product(model, order=2)
        calc.add_excitations()
        data[label].append(calc.run(threads=1).band_branches(q))

bands = data

"""Open three-leg ladder on the half-spin plateau. The rung exchange is one."""
import json
import glc

m = glc.model(field=[0, 0, .75])
legs = [m.add_spin(.5, [j/3]) for j in range(3)]
for a, b in zip(legs, legs[1:]):
    m.add_exchange(a, b, [0], 1)
links = [m.add_exchange(a, a, [1], 1).bond for a in legs]

data = {}
for j, (a, link) in enumerate(zip(legs, links), 1):
    probes = {
        "z": glc.spin("z", site=a),
        "zz": glc.bond_operator([link], [[0,0,0], [0,0,0], [0,0,1]]),
        "pm": glc.bond_operator([link], [[1,0,0], [0,1,0], [0,0,0]]),
    }
    for label, op in probes.items():
        calc = glc.local_product(m, blocks=[legs], order=1)
        calc.add_observable(label, op)
        result = calc.run(threads=1)
        data[label+str(j)] = result.expectation(label, per="cell").coefficients

with open("result.json", "w") as f:
    json.dump({"base": bands, "correlations": data}, f, allow_nan=False)
