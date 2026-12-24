"""Kagome and pyrochlore response per spin, with nearest-neighbour exchange J = 1."""
import glc, json
from math import sqrt

kagome = glc.unit_cell([1,0], [.5,sqrt(3)/2], coordinates="fractional")
for p in ([0,0], [.5,0], [0,.5]):
    kagome.add_site(p)
pyro = glc.unit_cell([0,.5,.5], [.5,0,.5], [.5,.5,0], coordinates="fractional")
for p in ([0,0,0], [.5,0,0], [0,.5,0], [0,0,.5]):
    pyro.add_site(p)
data = {}
for cell, spin, order in [(kagome,.5,11), (kagome,1,11), (kagome,1.5,9), (pyro,.5,11), (pyro,1,10)]:
    model = glc.model(cell, spin=spin)
    model.add_exchange(glc.neighbours(cell), 1)
    limits = dict(max_clusters=4000000, max_local_workspace_bytes=16*1024**3)
    calc = glc.high_temperature(model, order=order, symmetry=True, limits=limits,
                                arithmetic="rational" if spin == .5 else "floating")
    calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=2)
    key = f"kagome_{int(2*spin)}" if cell is kagome else f"pyrochlore_S{spin}"
    data[key] = dict(C=r.heat_capacity().coefficients, chi=r.susceptibility("z").coefficients)
with open("result.json","w") as f:
    json.dump(data, f, default=str)
