"""Longitudinal response with η multiplying the two ladder-operator products."""
import glc
import json
from math import sqrt

cells = {
    "line": glc.unit_cell([1]),
    "square": glc.unit_cell([1,0],[0,1]),
    "tri": glc.unit_cell([1,0],[.5,sqrt(3)/2]),
}

data = {}
for name,cell in cells.items():
    cell.add_site([0,0,0])
    for spin in (.5,1,1.5):
        for eta in (0,.125,.25,.375,.5):
            m = glc.model(cell,spin=spin)
            t = -4*eta  # S⁺S⁻ + S⁻S⁺ = 2(SˣSˣ + SʸSʸ)
            m.add_exchange(glc.neighbours(cell),[[t,0,0],[0,t,0],[0,0,-2]])
            c = glc.high_temperature(m,order=6,symmetry=True)
            c.add_observable("z",glc.spin("z"))
            data[f"{name},{spin},{eta}"] = c.run(threads=1).susceptibility("z").coefficients

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
