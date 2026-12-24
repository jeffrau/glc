"""Three deviations on one site, Jz = 1. The field selects the all-up vacuum."""
import glc, json

_, _, sz = glc.spin_components()
data = []
for s, d, h in [(2, 1, 10), (2, 2, 10), (2, 1.5, 10), (1.5, 1, 9)]:
    m = glc.model(field=[0, 0, h])
    a = m.add_spin(s, [0], onsite=-d*sz**2)
    m.add_exchange(a, a, [1], -1)
    calc = glc.ising(m, axes=[[0,0,1]], order=4)
    calc.add_excitations(levels=[[3]])
    r = calc.run(threads=3)
    data.append([s,d,h,r.band_branches([[0],[.125],[.25],[.5]])])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
