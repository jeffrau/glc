"""Uniform spin-half Heisenberg chain. Susceptibility per spin for J = 1."""
import json
import glc

model = glc.model()
a = model.add_spin(0.5)
model.add_exchange(a, a, [1], 1)  # Antiferromagnetic nearest-neighbor exchange.
# Two field insertions in log Z give χ through β²⁵ at thermal order 26.
calc = glc.high_temperature(model, order=26, symmetry=True)
calc.add_observable("spin", glc.spin("z"))
result = calc.run(threads=4)
heat = glc.high_temperature(model, order=32, symmetry=True, limits=dict(max_clusters=1_500_000))
with open("result.json", "w") as f:
    json.dump(dict(C=heat.run(threads=4).heat_capacity().coefficients,
                   chi=result.susceptibility("spin").coefficients), f)
