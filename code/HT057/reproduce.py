"""Bernoulli dilution. An induced cluster of n sites has occupation weight p^n."""
import glc, json

fcc = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
bcc = glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1])
sc = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
data = {}
for name,cell,kc,step in [("sc",sc,.495,2), ("bcc",bcc,.344,2), ("fcc",fcc,.221,1)]:
    cell.add_site([0,0,0])
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),[[-2,0,0],[0,-2,0],[0,0,0]])
    ks = [kc*10/j for j in range(10,0,-step)]
    c = glc.nlce(m, order=6 if name=="fcc" else 7, betas=ks, symmetry=True, limits=dict(max_clusters=2000000))
    c.add_static_structure_factor({"x":glc.spin([2,0,0])},momenta=[[0,0,0]])
    r = c.run(threads=4)
    t = glc.high_temperature(m,order=7 if name=="fcc" else 6,symmetry=True,arithmetic="rational")
    data[name] = [r.variance("x",momentum=[0,0,0]).increments, t.run(threads=1).energy.coefficients_text]
with open("result.json","w") as f:
    json.dump(data, f, allow_nan=False)
