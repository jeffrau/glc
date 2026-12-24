"""EN05 Figs. 2–4, square Ising model in Pauli units, no boundary field for h ≥ hc."""
import json
import glc

cell = glc.unit_cell([1,0],[0,1])
cell.add_site([0,0])
x, y = ([1,0],.5), ([0,1],.5)
fields = [3.044,3.048,3.05,3.075] + [i/10 for i in range(31,51)] + [i/2 for i in range(11,21)]
out = {}
for h in fields:
    # Use dense diagonalization at selected fields for convergence. Rotating x to z preserves entropy.
    dense = h in [3.5,4.8,6.5,7.5,8.5,9.0,9.5,10.0]
    m = glc.model(cell, spin=.5, field=[0,0,2*h] if dense else [2*h,0,0])
    m.add_exchange(glc.neighbours(cell), [[-4,0,0],[0,0,0],[0,0,0]] if dense
                                        else [[0,0,0],[0,0,0],[0,0,-4]])
    calc = glc.nlce(m, order=12, ground_state=True, expansion=glc.rectangles(),
                    solver="ed" if dense else "auto")
    for name, planes in [("line",[x]), ("corner",[x,y])]:
        r = glc.renyi_entropy(calc, planes=planes, indices=[1,2,10], threads=2)
        out[f"{name}{h}"] = r.to_dict()

with open("result.json","w") as f:
    json.dump(out,f)
