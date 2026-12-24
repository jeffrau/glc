"""Davis linked-spin expansion about a staggered molecular field."""
import glc
import json

cells = {"chain": glc.unit_cell([1]), "square": glc.unit_cell([1,0],[0,1]),
         "sc": glc.unit_cell([1,0,0],[0,1,0],[0,0,1]),
         "bcc": glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1])}
data = {}
for name,cell in cells.items():
    cell.add_site([0,0,0])
    z = dict(chain=2,square=4,sc=6,bcc=8)[name]
    for s in [.5,1,1.5,2,2.5]:
        # A π rotation about x makes the two molecular fields parallel.
        # Up to auxiliary order seven the energy is cubic in x² without a constant.
        samples = data[f"{name}_{s}"] = []
        for x in [1,2,3,4]:
            m = glc.model(cell,spin=s)
            m.add_exchange(glc.neighbours(cell),[[x,0,0],[0,-x,0],[0,0,-1]])
            c = glc.high_field(m,reference_fields=[[0,0,z*s]],order=7,
                               algorithm="abstract_graphs",limits={"max_clusters":2000000})
            samples.append(c.run(threads=3).energy.coefficients)
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
