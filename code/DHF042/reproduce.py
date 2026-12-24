"""High-field pyrochlore Ising expansion in x=J/(2h), Eqs. (4) and (5)."""
import json,glc

cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0], coordinates="fractional")
for point in ([0,0,0],[.5,0,0],[0,.5,0],[0,0,.5]):
    cell.add_site(point)
model = glc.model(cell, spin=.5, field=[0,0,1])
model.add_exchange(glc.neighbours(cell), [[4,0,0],[0,0,0],[0,0,0]])
calc = glc.ising(model, axes=[[0,0,1]]*4, order=9, algorithm="sites", symmetry=True,
                 limits=dict(max_clusters=2000000))
calc.add_excitations()
r = calc.run(threads=4)
with open("result.json","w") as f:
    json.dump(r.to_dict(),f,allow_nan=False)
