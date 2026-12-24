"""Ground-state and thermal response of the transverse Ising ferromagnet."""
import glc
import json, numpy as np

cells = {"sc":([1,0,0],[0,1,0],[0,0,1]),
         "bcc":([-1,1,1],[1,-1,1],[1,1,-1]),
         "fcc":([0,1,1],[1,0,1],[1,1,0])}
data = {}
for s in (1,2,10):
    for name,axes in cells.items():
        cell = glc.unit_cell(*axes)
        cell.add_site([0,0,0])
        # Set Δ to one, with the spin normalization of Eq. (1).
        m = glc.model(cell,spin=s,field=[1/(2*s),0,0])
        m.add_exchange(glc.neighbours(cell),[[0,0,0],[0,0,0],[0,0,-1/s**2]])
        c = glc.ising(m,order=5 if s<10 else 3,algorithm="sites",axes=[[1,0,0]],symmetry=True)
        c.add_static_response(glc.spin([0,0,1/s]))
        data[f"{name},{s}"] = c.run(threads=1).static_response().susceptibility.coefficients

data = {"cold":data, "levels":{}}

for s in (2,10):
    # A return path with five exchanges and two probe insertions hits
    # each site at most seven times. A fourth local excitation needs eight.
    h = np.diag(np.arange(4)/(2*s))
    m = np.arange(1,4)
    x = np.diag(np.sqrt(m*(2*s-m+1))/(2*s),1)
    x += x.T.copy()
    for name,axes in cells.items():
        cell = glc.unit_cell(*axes)
        site = cell.add_site([0,0,0])
        model = glc.model(cell, sites={site:glc.local_space(h.tolist(), {"x":x.tolist()},physical_spins=1)})
        for link in glc.neighbours(cell):
            model.add_product(link,"x","x",-1)
        c = glc.local_product(model,order=5,algorithm="abstract_graphs")
        c.add_static_response(glc.operator(site,"x"))
        r = c.run(threads=2)
        data["levels"][f"{name},{s}"] = r.static_response().susceptibility.coefficients

# Each grid samples the response at fixed transverse field.
jobs = [
    ('fcc', 1, 5, [(14, 0.022), (17, 0.029)]),
    ('sc', 1, 5, [(13, 0.022), (16, 0.029)]),
    ('bcc', 1, 5, [(14, 0.062), (17, 0.077)]),
    ('fcc', 2, 4, [(6, 0.011), (8, 0.017)]),
    ('fcc', 10, 2, [(12, 0.023), (17, 0.032)]),
]
for name, s, sites, grids in jobs:
    cell = glc.unit_cell(*cells[name])
    cell.add_site([0,0,0])
    data[f"{name},{s}"] = []
    for degree, span in grids:
        nodes = np.polynomial.chebyshev.chebpts1(degree+1)
        samples = []
        for j in span*nodes:
            # Work in the transverse z basis. The exchange and probe point along x.
            m = glc.model(cell,spin=s,field=[0,0,1/(2*s)])
            m.add_exchange(glc.neighbours(cell),[[-float(j)/s**2,0,0],[0,0,0],[0,0,0]])
            c = glc.nlce(m,betas=[1,2,5,10],order=sites, arithmetic="double")
            c.add_observable("x", glc.spin([1/s,0,0]))
            r = c.run(threads=2).susceptibility("x")
            samples.append(r.increments)
        data[f"{name},{s}"].append(dict(nodes=nodes.tolist(),span=span,samples=samples))

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
