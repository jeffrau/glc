"""Plaindoux, Phys. Lett. A 49, 1 (1974). Spin-S XXZ chain at infinite temperature.

    H = 2 Σ_M [J∥ Sᶻ_M Sᶻ_{M+1} + J⊥ (Sˣ_M Sˣ_{M+1} + Sʸ_M Sʸ_{M+1})],  J⊥ = 1.
Sixth frequency moments <ω⁶> of the longitudinal (zz) and transverse (xx) spin correlations
at wavevector k, for four spins, four values of Δ = J∥/J⊥ and five values of k.
"""
import json
import glc

data = {}
for S in (0.5, 1, 1.5, 2):
    for Delta in (0, 0.5, 1, -1):
        model = glc.model()
        a = model.add_spin(S)
        model.add_exchange(a, a, [1], [[2, 0, 0], [0, 2, 0], [0, 0, 2*Delta]])
        # At k = 0 large terms cancel to zero, so quadruple precision is needed.
        calc = glc.frequency_moments(model, order=6, arithmetic="quad")
        calc.add_observable("x", glc.spin("x"))
        calc.add_observable("z", glc.spin("z"))
        result = calc.run()
        for axis in ("x", "z"):
            for i in range(5):  # k = iπ/4. GLC takes k/2π.
                moments = result.frequency_moments(axis, momentum=[i/8])
                # The paper divides by the zeroth moment, X = S(S+1)/3.
                data[f"S = {S}, Δ = {Delta}, {axis}, k = {i}π/4"] = (moments[6]/moments[0]).real

with open("result.json", "w") as f:
    json.dump(data, f)
