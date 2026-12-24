"""Zero and nonzero D samples of the ratio extrapolations in Figs. 1 and 2."""
import glc
import json

data = {}
for name,cell in [("sc",glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional")),
                  ("bcc",glc.unit_cell([1,0,0],[0,1,0],[0,0,1],coordinates="fractional"))]:
    cell.add_site([0,0,0])
    cell.add_site([.5,.5,.5])
    for r in (0,1):
        m = glc.model(cell,spin=1)
        m.add_exchange(glc.neighbours(cell),[[r,0,0],[0,r,0],[0,0,1]])
        # Two source insertions, plus seven exchange powers on the doubled cell.
        # The number of translations before symmetry reduction exceeds 100,000.
        c = glc.high_temperature(m,order=9,symmetry=True,limits=dict(max_clusters=2_000_000))
        c.add_observable("staggered",glc.spin("z", weights=[1,-1]))
        data[f"{name},{r}"] = c.run(threads=1).susceptibility("staggered").coefficients

base=data
import glc, json, numpy as np
_, _, sz = glc.spin_components()
data = {}
for name, cell in [("sc", glc.unit_cell([1,0,0],[0,1,0],[0,0,1])), ("bcc", glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]))]:
    site = cell.add_site([0,0,0])
    data[name] = []
    # π rotation on one sublattice makes the Ising exchange ferromagnetic
    # and maps the staggered z field to a uniform one. Set D = 1.
    betas = np.linspace(.55, 2.55, 21)
    for degree, span in [(12,.063), (15,.069)]:
        nodes = np.polynomial.chebyshev.chebpts1(degree+1)
        samples = []
        for u in nodes*span:
            model = glc.model(cell, spin=1)
            model.set_onsite(site, -sz**2)
            model.add_exchange(glc.neighbours(cell), [[0,0,0],[0,0,0],[0,0,-float(u)]])
            # Seven exchange factors can connect eight sites.
            calc = glc.nlce(model, order=8, expansion=glc.sites(), betas=betas.tolist())
            calc.add_observable("z", glc.spin("z"))
            response = calc.run(threads=3)
            samples.append(response.susceptibility("z").increments)
        data[name].append(dict(span=span, betas=betas.tolist(), nodes=nodes.tolist(), samples=samples))
data=dict(base=base,ising=data)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
