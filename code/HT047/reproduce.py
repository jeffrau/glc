"""XY pair correlations and spherical moments on the cubic lattices."""
import glc
import json

sc = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
bcc = glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1])
data = {}
for name,cell,n in [("sc",sc,7),("bcc",bcc,6)]:
    cell.add_site([0]*3)
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),[[-2,0,0],[0,-2,0],[0,0,0]])
    # Displacement-resolved correlations exceed 100,000 translated graphs.
    c = glc.high_temperature(m,order=n,limits=dict(max_clusters=8_000_000))
    c.add_static_structure_factor({"x":glc.spin([2,0,0])})  # Pauli normalization
    # Energy fixes the first-neighbour series and is cheaper through tenth order.
    t = glc.high_temperature(m,order=10,arithmetic="rational",symmetry=True,
                             limits=dict(max_clusters=2_000_000))
    data[name] = [c.run(threads=1).to_dict()["static_structure"]["covariance"],
                  t.run(threads=1).energy.coefficients_text]
# Check the fifth-order radial sums in a different, two-site primitive cell.
for name,cell in [("sc",glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional")),
                  ("bcc",glc.unit_cell([1,0,0],[0,1,0],[0,0,1],coordinates="fractional"))]:
    cell.add_site([0,0,0])
    cell.add_site([.5,.5,.5])
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),[[-2,0,0],[0,-2,0],[0,0,0]])
    c = glc.high_temperature(m,order=5,limits=dict(max_clusters=1_000_000))  # Double the translation count.
    c.add_static_structure_factor({"y":glc.spin([0,2,0])})
    data[name].append(c.run(threads=1).to_dict()["static_structure"]["covariance"])

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
