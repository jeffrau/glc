import glc, json
from math import sin, cos, pi

with open("times.json") as f:
    grids = json.load(f)
models = {
    "cubic": ((0,0,-4), 0, [1,0,0]),
    "squareI": ((0,0,-4), 2, [1,0,0]),
    "squareX": ((-4,-4,-.6), 0, [1,0,0]),
    "squareIz": ((0,0,-4), 2, [0,0,1]),
    "squareXtilt": ((-4,-4,-.6), 0, [sin(pi/20),0,cos(pi/20)]),
}
result = {}
for name, ((x,y,z), field, direction) in models.items():
    d = 3 if name == "cubic" else 2
    axes = [[int(i == j) for i in range(d)] for j in range(d)]
    cell = glc.unit_cell(*axes)
    a = cell.add_site([0]*d)
    m = glc.model(cell, spin=.5, field=[field,0,0])
    for step in axes:
        m.add_exchange(a, a, step, [[x,0,0],[0,y,0],[0,0,z]])
    calc = glc.quench_nlce(m, initial=glc.spin_product(direction), times=grids[name],
                           expansion=glc.sites(), order=7 if d==3 else 8, solver="ed")
    calc.add_expectation("X", glc.spin([2,0,0]))
    result[name] = calc.run(threads=1).to_dict()

# Two independent copies in every cell give the product of the two
# local means on precisely the same finite support, before subtraction.
m = glc.model(glc.unit_cell([1,0],[0,1]), field=[2,0,0])
a = m.add_spin(.5,[0,0])
b = m.add_spin(.5,[.1,0])
for i in (a,b):
    for v in ([1,0],[0,1]):
        m.add_exchange(i,i,v,[[0,0,0],[0,0,0],[0,0,-4]])
# The zero link only locates the probe along an existing cell edge.
m.add_exchange(a,b,[1,0],0.)
c = glc.quench_nlce(m, initial=glc.spin_product([1,0,0]), times=grids["squarePair"],
                    expansion=glc.cells(), order=6, solver="krylov")
for i,name in [(a,"pair"),(b,"product")]:
    op = glc.bond_operator(m.cell.bond(a,i,[1,0]),[[4,0,0],[0,0,0],[0,0,0]])
    c.add_expectation(name,op)
result["squarePair"] = c.run(threads=1).to_dict()
with open("result.json","w") as f:
    json.dump(result,f,allow_nan=False)
