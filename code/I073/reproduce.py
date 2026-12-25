"""Zheng, Singh and Oitmaa, Phys. Rev. B 55, 8052 (1997), cond-mat/9611172. Cu2(C5H12N2)2Cl4.

Spin-1/2 Heisenberg ladder in zero field,
    H = J⊥ Σ_i S_{1,i}·S_{2,i} + J∥ Σ_i (S_{1,i}·S_{1,i+1} + S_{2,i}·S_{2,i+1}),
where i counts the rungs and 1, 2 the legs. High-temperature series for the uniform
susceptibility per spin, in powers of β = J⊥/T with J⊥ = 1.
"""
import json
import glc

# The coefficient of β^m is a polynomial in y = J∥/J⊥ of degree m ≤ 9. Ten values fix it.
ratios = [-1, -0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8]

data = []
for y in ratios:
    cell = glc.unit_cell([1])
    leg1, leg2 = cell.add_site([0]), cell.add_site([0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(leg1, leg2, [0], 1)
    if y:
        model.add_exchange(leg1, leg1, [1], y)
        model.add_exchange(leg2, leg2, [1], y)

    # The order counts two powers of β that belong to the field, so 11 gives Tχ to β⁹.
    calc = glc.high_temperature(model, order=11)
    calc.add_observable("Sz", glc.spin("z"))
    data.append([y, calc.run(threads=8).susceptibility("Sz").coefficients])

with open("result.json", "w") as f:
    json.dump(data, f)
