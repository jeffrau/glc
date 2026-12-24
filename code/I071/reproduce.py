"""Columnar dimers, including the diagonal and axial frustrating bonds."""
import glc
import json

cell = glc.unit_cell([2,0],[0,1],coordinates="fractional")
a,b = cell.add_site([0,0]),cell.add_site([.5,0])
data = {}
for j2,j3 in [(.5,0),(.6,0),(.4,.2),(.5,.25)]:
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),1)
    m.add_exchange(glc.neighbours(cell,shell=2),j2)
    if j3:
        m.add_exchange(glc.neighbours(cell,shell=3),j3)
    # Allow extra translated clusters for the two extended exchange shells.
    calc = glc.local_product(m,blocks=[[a,b]],order=5,symmetry=True,
                             limits=dict(max_clusters=3_000_000))
    calc.add_static_structure_factor({"z":glc.spin("z")})
    r = calc.run(threads=1)
    intra = r.physical_correlation("z",a,b)
    inter = r.physical_correlation("z",b,a,[1,0])
    data[f"{j2},{j3}"] = [r.energy.coefficients,
                           [v.real for v in intra],[v.real for v in inter]]


for pattern, shift in [("columnar", 0), ("staggered", 1)]:
    cell = glc.unit_cell([2,0], [shift,1], coordinates="cartesian")
    a,b = cell.add_site([0,0]), cell.add_site([1,0])
    for j3 in (.3,.4,.5,.6):
        m = glc.model(cell, spin=.5)
        m.add_exchange(glc.neighbours(cell), 1)
        m.add_exchange(glc.neighbours(cell, shell=3), j3)
        c = glc.local_product(m, blocks=[[a,b]], order=5, symmetry=True,
                              limits=dict(max_clusters=3_000_000))
        data[f"{pattern},{j3}"] = c.run(threads=2).energy.coefficients
    if shift == 0:
        for j2 in (.4,.5,.6,.7):
            m = glc.model(cell, spin=.5)
            m.add_exchange(glc.neighbours(cell), 1)
            m.add_exchange(glc.neighbours(cell, shell=2), j2)
            c = glc.local_product(m, blocks=[[a,b]], order=4, symmetry=True)
            c.add_static_structure_factor({"z":glc.spin("z")})
            r = c.run(threads=2)
            intra = r.physical_correlation("z", a, b)
            inter = r.physical_correlation("z", b, a, [1,0])
            data[f"D,{j2}"] = [12*(x-y).real for x,y in zip(inter,intra)]
with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
