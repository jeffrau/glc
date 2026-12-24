"""Spin-half antiferromagnetic Heisenberg chain, x = J/T and J = 1."""
import glc
import json

m = glc.model()
s = m.add_spin(.5)
link = m.add_exchange(s, s, [1], 1)
spin = glc.spin("z")
current = glc.bond_operator(link.bond, [[0,1,0],[-1,0,0],[0,0,0]])

# Equal-time correlations and the nearest-neighbor first-moment sum rule.
calc = glc.high_temperature(m, order=12, symmetry=True)
calc.add_frequency_moments({"z":spin}, powers=[0])
r = calc.run(threads=4)
data = {"equal":[r.frequency_moment_at("z", 0, delta=[d]).real.coefficients for d in range(13)]}

# The spin continuity equation transfers two commutators to current insertions.
for p in (1,3,5,7):
    calc = glc.high_temperature(m, order=10-p, symmetry=True)
    calc.add_frequency_moments({"j":current}, powers=[p])
    r = calc.run(threads=4)
    data[str(p)] = [r.frequency_moment_at("j", p, delta=[d]).real.coefficients for d in range(13)]

# Only the infinite-temperature coefficient is needed at frequency power 12.
calc = glc.frequency_moments(m, order=12)
calc.add_observable("z", spin)
r = calc.run(threads=1)
data["infinite"] = [r.frequency_correlation("z", delta=[d]).real for d in range(13)]

with open("result.json","w") as f:
    json.dump(data, f, allow_nan=False)
