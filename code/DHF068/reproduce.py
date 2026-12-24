"""Hida's square bilayer. Expand in J/J′ with unit rung exchange."""
import json
import glc

rung = glc.block()
top, bottom = rung.add_spin(0.5), rung.add_spin(0.5)
rung.add_exchange(top, bottom, 1)

model = glc.model(glc.unit_cell([1, 0], [0, 1]))
site = model.add_site(rung)
edges = glc.neighbours(model.cell)
for spin in (site[top], site[bottom]):
    for edge in edges:
        model.add_exchange(spin, spin, edge.reversed().shift, 1)

# Staggered within each plane and odd under interchange of the two layers.
q = [0.5, 0.5]
odd = glc.spin("z", weights=[1, -1])
response = glc.local_product(model, order=6, symmetry=True)
response.add_static_response(odd, wavevector=q)
chi = response.run(threads=3).static_response().susceptibility

layer = glc.spin("z", weights=[1, 0])
calc = glc.local_product(model, order=6, symmetry=True)
calc.add_static_structure_factor({"layer": layer}, momenta=[q])
r = calc.run(threads=3)
sq = r.variance("layer", momentum=q, per="cell")
xi = r.correlation_length_squared("layer", momentum=q)
with open("result.json", "w") as f:
    json.dump([chi.coefficients, sq.coefficients, xi.coefficients], f, allow_nan=False)
