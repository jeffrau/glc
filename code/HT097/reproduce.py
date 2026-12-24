"""Domb and Wood. Evaluate Eqs. (5)–(8) for the linear lattice."""
import glc
import json

m = glc.model()
s = m.add_spin(.5)
m.add_exchange(s,s,[1],-4)  # −J Sᵢ·Sⱼ / s² at J = 1
c = glc.high_temperature(m,order=10,arithmetic="rational")
c.add_observable("M",glc.spin([0,0,2]))  # unit saturation moment
r = c.run(threads=1)
data = [t.coefficients_text for t in (r.log_partition(),r.susceptibility("M"))]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
