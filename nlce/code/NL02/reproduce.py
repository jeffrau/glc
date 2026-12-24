import glc, json

with open("temperatures.json") as f:
    grid = json.load(f)
data = {}
cell = glc.unit_cell([1,1],[-1,1])
a, b = cell.add_site([0,0]), cell.add_site([1,0])
squares = glc.units([[a,b,a.at([1,0]),b.at([0,1])]])
m = glc.model(cell, spin=.5)
m.add_exchange(glc.neighbours(cell), 1)
data["squares"] = glc.nlce(m, expansion=squares, order=4, temperatures=grid["squares"]["T"]).run(threads=2).to_dict()

cell = glc.unit_cell([1,0],[.5,.75**.5])
a = cell.add_site([0,0])
up = glc.units([[a,a.at([1,0]),a.at([0,1])]])
m = glc.model(cell, spin=.5)
m.add_exchange(glc.neighbours(cell), [[0,0,0],[0,0,0],[0,0,1]])
data["triangles"] = glc.nlce(m, expansion=up, order=8, temperatures=grid["triangles"]["T"]).run(threads=2).to_dict()


# Eq. (14). Rotate x to z and trace the finite square-lattice graphs.
with open("cells.json") as f:
    inputs = json.load(f)

data["cells"] = {}
for name,(n,edges,signs) in inputs["jobs"].items():
    # One open Hamiltonian in an isolated primitive cell. This is the
    # extensive finite term, before site subtraction and lattice embedding.
    cell = glc.unit_cell([1,0],[0,1],coordinates="fractional")
    model = glc.model(cell,field=[0,0,0])
    sites = [model.add_spin(.5,[(i+.5)/(n+1),.5]) for i in range(n)]
    for (a,b),sign in zip(edges,signs,strict=True):
        model.add_exchange(sites[a],sites[b],[0,0],[[0,0,0],[0,0,0],[0,0,sign]])
    calc = glc.nlce(model, expansion=glc.cells(), order=1, arithmetic="floating",
                    temperatures=inputs["temperatures"][name[:2]])
    run = calc.run(threads=1)
    data["cells"][name] = [grid.at_order(1) for grid in (run.energy_per_cell,
                  run.entropy(per="cell"),run.heat_capacity(per="cell"))]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
