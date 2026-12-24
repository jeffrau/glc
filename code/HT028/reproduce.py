"""Kagome spin-half antiferromagnet in a uniform longitudinal field."""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1,0], [.5,sqrt(3)/2], coordinates="fractional")
for p in ([0,0], [.5,0], [0,.5]):
    cell.add_site(p)
links = glc.neighbours(cell)

def thermal(J, h, order, derivatives=2):
    model = glc.model(cell, spin=.5, field=[0,0,h])
    model.add_exchange(links, J)
    return glc.high_temperature(model, order=order, field_order=derivatives,
                                symmetry=True, arithmetic="rational", limits=dict(max_clusters=12_000_000))

# Seven values of h² resolve all field powers through thermal order twelve.
grid = [thermal(1,h,12).run(threads=12).log_partition().coefficients for h in range(7)]
calc = thermal(1,0,13)
calc.add_observable("z", glc.spin("z"))
r = calc.run(threads=5)
data = dict(field=grid, log_z=r.log_partition().coefficients, chi=r.susceptibility("z").coefficients)

# At J=0 and h=1 take exchange derivatives using H − JQ, Q = −Σ Sᵢ·Sⱼ.
calc = thermal(0,1,16,7)
calc.add_observable("exchange", glc.bond_operator(links,-1))
r = calc.run(threads=2)
data["exchange"] = [r.log_partition().coefficients]
for j in range(1,8):
    data["exchange"].append(r.field_derivative("exchange", j).coefficients)

with open("result.json", "w") as f:
    json.dump(data, f, default=str, allow_nan=False)
