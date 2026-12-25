"""Sur, Solid State Commun. 18, 755 (1976), Tables 1 and 2. Spin-1/2 chain.

    H = 2 Σ_i [J∥ Sᶻ_i Sᶻ_{i+1} + J⊥ (Sˣ_i Sˣ_{i+1} + Sʸ_i Sʸ_{i+1})].
Frequency moments through order ten, at infinite temperature, of the transverse correlation
<Sˣ_0(t) Sˣ_r(0)> on the same site (r = 0) and between neighbours (r = 1).
"""
import json
import glc

# With J⊥ = 1 the moments are polynomials in J∥². Six values of J∥ fix them.
data = {}
for J_par in range(6):
    model = glc.model()
    a = model.add_spin(0.5)
    model.add_exchange(a, a, [1], [[2, 0, 0], [0, 2, 0], [0, 0, 2*J_par]])
    calc = glc.frequency_moments(model, order=10)
    calc.add_observable("x", glc.spin("x"))
    result = calc.run()
    data[J_par] = [result.frequency_correlation("x", delta=[r]).real for r in (0, 1)]

with open("result.json", "w") as f:
    json.dump(data, f)
