"""Two radial moments at both ordering wavevectors of the columnar phase."""
import glc
import json

cell = glc.unit_cell([2,0],[0,1],coordinates="fractional")
a,b = cell.add_site([0,0]),cell.add_site([.5,0])
q = [[1,.5],[1,0]]  # (π,π) and (π,0) in the original square lattice.
data = {}
for j2 in (.5,.6):
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),1)
    m.add_exchange(glc.neighbours(cell,shell=2),j2)
    c = glc.local_product(m,blocks=[[a,b]],order=5,symmetry=True)
    c.add_static_structure_factor({"z":glc.spin("z")},momenta=q)
    r = c.run(threads=1)
    for k in q:
        data[f"{j2},{k[1]}"] = [r.variance("z",momentum=k).coefficients,
                                r.correlation_length_squared("z",momentum=k).coefficients]

# Figure 5. Columnar energies through six or seven and striped through six.
for j2 in (.3,.4,.5,.6,.7,.8):
    m = glc.model(cell, spin=.5)
    m.add_exchange(glc.neighbours(cell),1)
    m.add_exchange(glc.neighbours(cell,shell=2),j2)
    order = 7 if .4 <= j2 <= .7 else 6
    c = glc.local_product(m, blocks=[[a,b]], order=order, symmetry=True,
                          limits=dict(max_clusters=3_000_000))
    data[f"columnar,{j2}"] = c.run(threads=2).energy.coefficients

# In the striped tiling each 4 × 2 cell repeats the same four dimers.
strip = glc.unit_cell([4,0],[0,2],coordinates="cartesian")
sites = [strip.add_site(x) for x in [[0,0],[1,0],[0,1],[1,1],[2,0],[2,1],[3,0],[3,1]]]
blocks = [sites[i:i+2] for i in range(0,8,2)]
for j2 in (.3,.4,.5,.6,.7,.8):
    m = glc.model(strip, spin=.5)
    m.add_exchange(glc.neighbours(strip),1)
    m.add_exchange(glc.neighbours(strip,shell=2),j2)
    c = glc.local_product(m, blocks=blocks, order=6, symmetry=True,
                          limits=dict(max_clusters=3_000_000))
    data[f"striped,{j2}"] = c.run(threads=2).energy.coefficients

# Table II. The conjugate field strengthens horizontal and weakens vertical dimers.
cell = glc.unit_cell([2,2],[2,-2],coordinates="cartesian")
sites = [cell.add_site(x) for x in [[0,0],[1,0],[0,1],[1,1],[2,0],[2,1],[3,0],[3,1]]]
# Two parallel horizontal dimers followed by two vertical dimers (Fig. 1).
blocks = [sites[i:i+2] for i in range(0,8,2)]
for j2 in (0,.3,.4,.5,.6,.7,.8,1):
    fields = {}
    for h in ((0,) if j2 in (.3,.8) else (0,.005,.010,.015,.020,.030)):
        m = glc.model(cell, spin=.5)
        shifts = {cell.bond(a,b,[0,0]).key: (h if k<2 else -h) for k,(a,b) in enumerate(blocks)}
        for bond in glc.neighbours(cell):
            m.add_exchange(bond, 1 + shifts.get(bond.key,0))
        if j2:
            m.add_exchange(glc.neighbours(cell, shell=2), j2)
        c = glc.local_product(m, blocks=blocks, order=6, symmetry=True,
                              limits=dict(max_clusters=3_000_000))
        fields[str(h)] = c.run(threads=2).energy.coefficients
    data[str(j2)] = fields
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
