"""Rigol, Figs. 1 and 2(a). Start in the half-filled integrable chain at μ = 0."""
import json
import glc

# H₀ has nearest-neighbour hopping −1 and repulsion +1, with n − 1/2 = Sz.
model = glc.model()
site = model.add_spin(.5)
exchange = [[-2, 0, 0], [0, -2, 0], [0, 0, 1]]
first = model.add_exchange(site, site, [1], exchange)
# The second-neighbour term W is measured in the initial state at Λ = 0.
second = model.add_exchange(site, site, [2], [[0]*3 for _ in range(3)])

T = [10, 2]
calc = glc.nlce(model, expansion=glc.rectangles(), order=18, temperatures=T,
                arithmetic="double", limits=dict(nlce_plan_sectors=True,
                nlce_sector_streaming=True, max_local_workspace_bytes=26*2**30,
                max_device_workspace_bytes=20*2**30))
calc.add_expectation("W", glc.bond_operator(second.bond, exchange))
# Measure H₀ separately to check the energy from the spectrum.
calc.add_expectation("H0", glc.bond_operator(first.bond, exchange))
result = calc.run(threads=1)

# In one dimension the order-l sum equals the extensive l-site value
# minus the extensive (l−1)-site value, with open boundaries.
data = {"T": T}
for name, curve in [("E", result.energy), ("W", result.expectation("W")),
                    ("S", result.entropy()), ("H0", result.expectation("H0"))]:
    data[name] = [[v.real for v in curve.at_order(l)] for l in range(1, 19)]
with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
