"""Spin-half Heisenberg models with J = 1 on five three-dimensional lattices."""
import json
import glc

sc = [[1,0,0], [0,1,0], [0,0,1]]
bcc = [[-1,1,1], [1,-1,1], [1,1,-1]]
fcc = [[0,1,1], [1,0,1], [1,1,0]]
models = {"sc": (sc,11), "bcc": (bcc,10), "fcc": (fcc,9),
          "pyrochlore": ([[0,.5,.5], [.5,0,.5], [.5,.5,0]],11)}
data = {}
for name, (vectors, order) in models.items():
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    cell.add_site([0,0,0])
    if name == "pyrochlore":
        for p in ([.5,0,0], [0,.5,0], [0,0,.5]):
            cell.add_site(p)
    model = glc.model(cell, spin=.5)
    model.add_exchange(glc.neighbours(cell), 1)
    calc = glc.high_temperature(model, order=order, symmetry=True, arithmetic="rational",
                                limits=dict(max_clusters=5_000_000))
    calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=6)
    data[name] = dict(a=r.log_partition().coefficients, b=r.susceptibility("z").coefficients)

# Semi-simple cubic. The four sites have three neighbours each.
cell = glc.unit_cell(*sc)
a, b, c, d = [cell.add_site([0,0,0]) for _ in range(4)]
model = glc.model(cell, spin=.5)
for site in (b,c,d):
    model.add_exchange(a, site, [0,0,0], 1)
for u,v,shift in zip((b,c,d), (c,d,b), sc):
    model.add_exchange(u, v, shift, 1)
limits = dict(max_clusters=12_000_000)
zero = glc.high_temperature(model, order=16, limits=limits)
calc = glc.high_temperature(model, order=15, limits=limits)
calc.add_observable("z", glc.spin("z"))
data["ssc"] = dict(a=zero.run(threads=4).log_partition().coefficients,
                   b=calc.run(threads=4).susceptibility("z").coefficients)

with open("result.json", "w") as f:
    json.dump(data, f, default=str, allow_nan=False)
