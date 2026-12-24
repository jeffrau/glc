"""FCC spin one. The exchange per bond is −2J times diag(R,R,1)."""
import glc, json, math, numpy as np
_, _, sz = glc.spin_components()
cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
a = cell.add_site([0,0,0])
data = {}
# Two derivatives consume two orders of log Z.
for r in [0, .5, -.5, 1, -1, 2, -2, 1.5, -1.5]:
    model = glc.model(cell, spin=1)
    model.add_exchange(glc.neighbours(cell), [[-2*r,0,0],[0,-2*r,0],[0,0,-2]])
    calc = glc.high_temperature(model, order=8, symmetry=True, limits=dict(max_clusters=300000))
    calc.add_observable("z", glc.spin("z"))
    data[f"fcc:{r}"] = calc.run(threads=6).to_dict()

# At β=1 expand in J with D fixed. A connected sixth-order term spans
# at most seven sites. Resolve the seventh increment on a separate grid.
data["six"] = []
for degree, span in [(15,.23), (18,.32)]:
    nodes = np.polynomial.chebyshev.chebpts1(degree+1)
    samples = []
    for u in nodes*span/24:
        model = glc.model(cell, spin=1)
        model.set_onsite(a, -1.5*sz**2)
        model.add_exchange(glc.neighbours(cell), [[-1.5*u,0,0],[0,-1.5*u,0],[0,0,-2*u]])
        calc = glc.nlce(model, order=6, expansion=glc.sites(), betas=[1.])
        calc.add_observable("z", glc.spin("z"))
        response = calc.run(threads=3)
        samples.append([v[0] for v in response.susceptibility("z").values])
    data["six"].append(dict(span=span, nodes=nodes.tolist(), samples=samples))

data["seven"] = []
for degree, span in [(14,.72),(17,.78)]:
    nodes = np.polynomial.chebyshev.chebpts1(degree+1)
    samples = []
    for u in nodes*span/24:
        model = glc.model(cell, spin=1)
        model.set_onsite(a, -1.5*sz**2)
        model.add_exchange(glc.neighbours(cell), [[-1.5*u,0,0],[0,-1.5*u,0],[0,0,-2*u]])
        calc = glc.nlce(model, order=7, expansion=glc.sites(), betas=[1.], arithmetic="double",limits=dict(max_clusters=1000000))
        calc.add_observable("z", glc.spin("z"))
        response = calc.run(threads=3)
        samples.append([v[0] for v in response.susceptibility("z").increments])
    data["seven"].append(dict(span=span, nodes=nodes.tolist(), samples=samples))

data["field"] = []
for x, y, r in [(1.5,0.,.75),(1.5,1.,.75),(.8,0.,.25),(.8,.6,.25)]:
    p = 2*math.sinh(y)/(math.exp(-x)+2*math.cosh(y))
    for degree, span in [(14,.45), (18,.54)]:
        nodes = np.polynomial.chebyshev.chebpts1(degree+1)
        samples = []
        for u in nodes*span/24:
            model = glc.model(cell, spin=1)
            model.set_onsite(a, -x*sz**2 - float(y-24*u*p)*sz)
            model.add_exchange(glc.neighbours(cell), [[-2*r*u,0,0],[0,-2*r*u,0],[0,0,-2*u]])
            calc = glc.nlce(model, order=4, expansion=glc.sites(), betas=[1.])
            if y:
                calc.add_expectation("z", glc.spin("z"))
                values = calc.run(threads=3).expectation("z").values
            else:
                values = calc.run(threads=3).heat_capacity().values
            samples.append(values[-1][0])
        data["field"].append(dict(x=x, y=y, r=r, span=span, nodes=nodes.tolist(), samples=samples))


with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
