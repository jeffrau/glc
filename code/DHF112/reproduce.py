"""Brenig and Grzeschik, Eq. (1). The four sites run clockwise from bottom left."""
import json
import glc

cell = glc.unit_cell([1,0], [0,1])
a, b, c, d = [cell.add_site(p) for p in ([0,0], [0,.5], [.5,.5], [.5,0])]
block = [[a,b,c,d]]
q = [[0,0], [.5,.5], [.5,0], [.17,.29]]

# Seven directions resolve the degree-six energy polynomial. Reserve an eighth check.
samples = []
for j1, j2 in [(1,0), (1,.5), (1,-.5), (1,1), (1,-1), (1,.875), (1,-.875), (0,1)]:
    m = glc.model(cell, spin=0.5)
    for u, v in [(a,b), (b,c), (c,d), (d,a)]:
        m.add_exchange(u, v, [0,0], 1)
    # Straight links carry j1 and diagonals across each weak square carry j2.
    for u, v, w, shift in [(b,a,d,[0,1]), (c,d,a,[0,1]), (c,b,a,[1,0]), (d,a,b,[1,0])]:
        m.add_exchange(u, v, shift, j1)
        m.add_exchange(u, w, shift, j2)

    # Degree five is available on two directions only.
    order = 5 if j1 == 1 and j2 in (0,1) else 4
    calc = glc.local_product(m, blocks=block, order=order, symmetry=True)
    calc.add_excitations(momenta=q)
    r = calc.run(threads=1).to_dict()
    ground = glc.local_product(m, blocks=block, order=6, symmetry=True)
    e = ground.run(threads=1).energy_per_cell.coefficients
    samples.append([j1, j2, e, r])

with open("result.json", "w") as f:
    json.dump(dict(samples=samples), f, allow_nan=False)
