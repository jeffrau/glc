"""Oitmaa, Hamer and Zheng, Table 5.1. Spin ½, λ = Jxy/Jz."""
import json
import glc

square = glc.unit_cell([1,0], [0,1])
cubic = glc.unit_cell([1,0,0], [0,1,0], [0,0,1])
data = {}
for name, cell, order in [("square", square, 14), ("cubic", cubic, 12)]:
    cell.add_site([0,0,0])
    model = glc.model(cell, spin=0.5)
    # Rotate the B sublattice by π about y. Néel order now fits in one site.
    model.add_exchange(glc.neighbours(cell), [[-1,0,0], [0,1,0], [0,0,-1]])
    # The cubic calculation needs millions of orbits. Both exceed the 100,000 default.
    calc = glc.ising(model, axes=[[0,0,1]], order=order, algorithm="sites",
                     symmetry=True, limits=dict(max_clusters=14_000_000))
    calc.add_observable("M", glc.spin("z"))  # Staggered z moment before rotation.
    result = calc.run(threads=6)
    data[name] = result.to_dict()

chain = glc.model()
a,b = chain.add_spin(.5,[0]),chain.add_spin(.5,[.5])
chain.add_exchange(glc.neighbours(chain.cell),1)
c = glc.local_product(chain,blocks=[[a,b]],order=7)
data["dimers"] = c.run(threads=1).energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
