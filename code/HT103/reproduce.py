"""Axial single-ion terms in the inverse susceptibility and heat."""
import glc
import json

sx, sy, sz = glc.spin_components()
cell = glc.unit_cell([1])
a = cell.add_site([0,0,0])
data = {}
for s in (.5,1,1.5,2):
    for d in (-2,-1,0,1,2):  # Resolve linear, quadratic and cubic powers of D.
        m = glc.model(cell,spin=s)
        m.add_exchange(a,a,[1],-2)
        m.set_onsite(a, -d * (sz**2 - s*(s+1)/3))
        c = glc.high_temperature(m,order=5)
        c.add_observable("z",glc.spin("z"))
        r = c.run(threads=1)
        data[f"{s},{d}"] = [r.energy.coefficients,r.susceptibility("z").coefficients]

# One exchange bond tests the coordination factor against a nine-state trace.
cell = glc.unit_cell([1])
a = cell.add_site([0])
b = cell.add_site([.5])
for d in (-2,-1,1,2):
    m = glc.model(cell,spin=1)
    m.add_exchange(a,b,[0],-2)
    for site in (a,b):
        m.set_onsite(site, -d * (3 * sz**2 - 2) / 3)
    c = glc.high_temperature(m,order=5)
    c.add_observable("z",glc.spin("z"))
    data[f"pair,{d}"] = c.run(threads=1).susceptibility("z").coefficients

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
