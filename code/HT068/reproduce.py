"""Longitudinal susceptibility, Eq. (5). No polygons occur on the line."""
import glc
import json

data = {}
for i in range(7):
    g = f"{-i}/3"  # transverse exchange, Ising through isotropic
    m = glc.model()
    s = m.add_spin(.5)
    m.add_exchange(s,s,[1],[[g,0,0],[0,g,0],[0,0,-2]])
    c = glc.high_temperature(m,order=9,arithmetic="rational")
    c.add_observable("z",glc.spin("z"))
    data[i] = c.run(threads=1).susceptibility("z").coefficients_text

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
