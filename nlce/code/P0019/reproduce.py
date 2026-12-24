"""GLC finite traces for the site expansion of zero-field spin-half Ising magnets."""
import glc, json

with open("cells.json") as f:
    inputs = json.load(f)

data = {}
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
    data[name] = [grid.at_order(1) for grid in (run.energy_per_cell,
                  run.entropy(per="cell"),run.heat_capacity(per="cell"))]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
