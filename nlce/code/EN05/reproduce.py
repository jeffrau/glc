import json
import glc

x, y = ([1,0],.5), ([0,1],.5)
out = {}
# Square Ising model, Pauli convention. Label fields in thousandths of J.
cell = glc.unit_cell([1,0],[0,1])
cell.add_site([0,0])
fields = [3044,3050] + list(range(3100,5100,100)) + list(range(5500,10500,500))
for kind,grid in [("corner",fields),("line",[3048,3075,3100])]:
    for h in grid:
        m = glc.model(cell, spin=.5, field=[2*h/1000,0,0])
        m.add_exchange(glc.neighbours(cell), [[0,0,0],[0,0,0],[0,0,-4]])
        # Complex vectors or full ED improve convergence for selected fields.
        limits = {"nlce_plan_sectors":True}
        if kind=="corner" and h in [3500, 4800, 6000, 6500, 7000, 7500, 8500, 9000, 9500]:
            limits["thermal_real_arithmetic"] = False
        c = glc.nlce(m, expansion=glc.rectangles(), order=16 if h<9000 else 12,
                     ground_state=True, solver="ed" if h==10000 else "auto", limits=limits)
        planes = [x,y] if kind=="corner" else [x]
        indices = [1] if kind=="line" else ([1,2,10] if h==3044 else [2])
        r = glc.renyi_entropy(c, planes=planes, indices=indices, threads=1)
        out[f"open_{kind}_{h}"] = r.to_dict()

with open("result.json","w") as f:
    json.dump(out, f, allow_nan=False)
