"""Isotropic square bilayer with unit rung exchange and intralayer exchange α."""
import json
import glc
import glc.experimental as ex

m = glc.model(glc.unit_cell([1, 0], [0, 1]))
a, b = [m.add_spin(0.5, [0, 0]) for _ in range(2)]
m.add_exchange(a, b, [0, 0], 1)
for site in (a, b):
    for delta in ([1, 0], [0, 1]):
        m.add_exchange(site, site, delta, 1)
calc = glc.local_product(m, blocks=[[a, b]], order=11)
line = ex.renyi_entropy(calc, planes=[([1, 0], 0.5)], indices=[2], threads=8)
response = glc.local_product(m, blocks=[[a, b]], order=11, algorithm="inverse_response")
response.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=[0.5, 0.5], gap=True)
r = response.run(threads=4).static_response()
with open("result.json", "w") as f:
    json.dump(dict(s2=list(line.series(2).coefficients), chi=list(r.susceptibility.coefficients),
                   gap=list(r.gap.coefficients)), f, allow_nan=False)
