"""Spin-half pyrochlore ferromagnet, J = −1."""
import json
import glc

pyro = glc.unit_cell([0, .5, .5], [.5, 0, .5], [.5, .5, 0], coordinates="fractional")
for position in ([0, 0, 0], [.5, 0, 0], [0, .5, 0], [0, 0, .5]):
    pyro.add_site(position)

data = {}
model = glc.model(pyro, spin=0.5)
model.add_exchange(glc.neighbours(pyro), -1)
# χ through β¹¹ needs thermal order 12. Pyrochlore already exceeds 1.5M orbits at 11.
calc = glc.high_temperature(model, order=12, symmetry=True,
                            limits=dict(max_clusters=25_000_000))
calc.add_observable("z", glc.spin("z"))
result = calc.run(threads=14)
chi = result.susceptibility("z")
# The [5,6] denominator roots supply the Curie temperature estimate.
data["pyrochlore"] = dict(chi=chi.coefficients, heat=result.heat_capacity().coefficients,
                  fits=glc.pade_table(chi))

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
