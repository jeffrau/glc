"""Polarized triplets on orthogonal dimers in a field of J/4."""
import json
import glc

cell = glc.unit_cell([1,1,0],[-1,1,0],[0,0,3],dimension=2,coordinates="cartesian")
a,b,c,d = [cell.add_site(p) for p in [[0,-.5],[0,.5],[.5,0],[1.5,0]]]
m = glc.model(cell,spin=.5,field=[0,0,.25])
m.add_exchange(a,b,[0,0],1)
m.add_exchange(c,d,[0,0],1)
m.add_exchange(glc.neighbours(cell),1)

data = {}
for name, order in [("one", 17), ("pair", 15)]:
    calc = glc.local_product(m, blocks=[[a,b],[c,d]], block_origins=[[0,0],[1,0]],
                             order=order, algorithm="abstract_graphs")
    if name == "one":
        calc.add_excitations()
    else:
        calc.add_two_particle()
    data[name] = calc.run(threads=10).to_dict()
with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
