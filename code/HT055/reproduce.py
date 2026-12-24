"""Spin-half XY model, hopping J. Y is the uniform Pauli-spin variance per spin."""
import glc, json

fcc = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
bcc = glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1])
sc = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
data = {}
for name, cell, n in [("sc",sc,9), ("bcc",bcc,8), ("fcc",fcc,7)]:
    cell.add_site([0,0,0])
    m = glc.model(cell, spin=.5)
    m.add_exchange(glc.neighbours(cell),[[-2,0,0],[0,-2,0],[0,0,0]])
    c = glc.high_temperature(m,order=n,symmetry=True,limits=dict(max_clusters=18000000))
    c.add_cumulants({"x": glc.spin([2,0,0])}, orders=[2])
    r = c.run(threads=4)
    data[name] = dict(Y=r.cumulant("x",2).coefficients, logZ=r.log_partition().coefficients,
                      C=r.heat_capacity().coefficients)
    if name == "fcc":
        h = glc.high_temperature(m, order=10, symmetry=True, arithmetic="rational",
                                 limits=dict(max_clusters=24000000)).run(threads=10)
        data[name].update(logZ=h.log_partition().coefficients_text, C=h.heat_capacity().coefficients_text)
with open("result.json","w") as f:
    json.dump(data, f, allow_nan=False)
