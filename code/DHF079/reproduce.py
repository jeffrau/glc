"""TlCuCl₃, Table III. Two dimer orientations per monoclinic cell."""
import json
import glc

cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,1])
a, b = cell.add_site([0,0,0]), cell.add_site([0,0,0])
c, d = cell.add_site([0,.5,.5]), cell.add_site([0,.5,.5])
model = glc.model(cell, spin=0.5)
for left, right in [(a, b), (c, d)]:
    model.add_exchange(left, right, [0,0,0], 5.68)
    for site in (left, right):
        model.add_exchange(site, site, [1,0,0], .34)
    model.add_exchange(left, right, [1,0,0], 1.70)
    model.add_exchange(right, left, [2,0,1], 2.56)

# From each chain to the other, the a+c/2 paths differ by ±b/2.
# Inversion exchanges the two spins. The glide interchanges chains and reverses b.
for left, right, target, far, y, z in [(a,b,c,d,0,0), (c,d,a,b,1,1)]:
    for dy in [0, -1]:
        shift = [1, y+dy, z]
        model.add_exchange(right, target, shift, -.57)
        if y+dy == 0:
            model.add_exchange(right, far, shift, .91)
        else:
            model.add_exchange(left, target, shift, .91)

calc = glc.local_product(model, blocks=[[a, b], [c, d]], order=6, symmetry=True,
                         # Two chains and both interchain directions exceed 100,000 clusters.
                         limits=dict(max_clusters=2_000_000))
calc.add_excitations()
data = calc.run(threads=5).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
