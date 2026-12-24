"""Transverse XXZ moments through tenth degree, with J⊥ = 1."""
import json
import glc

data = {}
for z in range(-5, 7):  # Eleven interpolation points and one independent test
    m = glc.model()
    a = m.add_spin(.5)
    m.add_exchange(a, a, [1], [[2,0,0], [0,2,0], [0,0,2*z]])
    calc = glc.frequency_moments(m, order=10)
    calc.add_observable("x", glc.spin("x"))
    result = calc.run(threads=1)
    data[z] = [result.frequency_correlation("x", delta=[r]).real for r in (0, 1)]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
