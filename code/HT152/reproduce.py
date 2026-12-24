"""Longitudinal and transverse sixth moments of an infinite XXZ chain."""
import glc
import json

data = {}
for s in (.5,1,1.5,2):
    for z in (0,.5,1,-1):
        m = glc.model()
        a = m.add_spin(s)
        m.add_exchange(a,a,[1],[[2,0,0],[0,2,0],[0,0,2*z]])  # J⊥ = 1
        c = glc.frequency_moments(m,order=6)
        c.add_observable("x",glc.spin("x"))
        c.add_observable("z",glc.spin("z"))
        r = c.run(threads=1)
        for axis in ("x","z"):
            for i in range(5):  # k = 0, π/4, π/2, 3π/4, π
                v = r.frequency_moments(axis,momentum=[i/8])
                data[f"{s},{z},{axis},{i}"] = (v[6]/v[0]).real

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
