"""Staggered in-plane susceptibility at zero temperature, Eqs. (18) and (19)."""
import glc
import json

sx, sy, sz = glc.spin_components()
sc = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
bcc = glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1])
data = {}
for name,cell in [("sc",sc),("bcc",bcc)]:
    a = cell.add_site([0,0,0])
    m = glc.model(cell,spin=1)
    m.set_onsite(a, sz**2)  # D = 1 selects the m = 0 vacuum.
    m.add_exchange(glc.neighbours(cell),1)
    c = glc.local_product(m,order=6,symmetry=True)
    # Each nearest-neighbour step has odd coordinate sum in either primitive basis.
    c.add_static_response(glc.spin("x"),wavevector=[.5,.5,.5])
    data[name] = c.run(threads=1).static_response().susceptibility.coefficients


# At D=0 the same isotropic model also fixes the thermal ratio at the
# origin of each phase diagram. Use a two-sublattice cell for the source.
data["thermal"] = {}
for name,cell in [("sc",glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional")),
                  ("bcc",glc.unit_cell([1,0,0],[0,1,0],[0,0,1],coordinates="fractional"))]:
    cell.add_site([0,0,0])
    cell.add_site([.5,.5,.5])
    m = glc.model(cell,spin=1)
    m.add_exchange(glc.neighbours(cell),1)
    c = glc.high_temperature(m,order=9,symmetry=True,limits=dict(max_clusters=2000000))
    c.add_observable("staggered",glc.spin("z",weights=[1,-1]))
    data["thermal"][name] = c.run(threads=1).susceptibility("staggered").coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
