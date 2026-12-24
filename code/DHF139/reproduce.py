"""Low-field diamond chain. Every vertical pair is in its conserved spin-one sector."""
import glc, json

data = []
for I, J, h in [(1, .5, .125), (1, .5, -.125), (.75, .25, .0625), (1.25, .75, .0625)]:
    m = glc.model(field=[0,0,h])
    pair, monomer = m.add_spin(1, [0]), m.add_spin(.5, [.5])
    for d in (0, -1):
        m.add_exchange(pair, monomer, [d], I)
    sign = 1 if h > 0 else -1
    calc = glc.ising(m, axes=[[0,0,sign], [0,0,-sign]], order=2)
    e = calc.run(threads=1).energy_per_cell.coefficients
    data.append([I, J, h, [e[0]+J/4, *e[1:]]])

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
