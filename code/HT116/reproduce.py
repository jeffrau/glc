"""Stolze, Viswanath and Müller, Z. Phys. B 89, 45 (1992), inset of Fig. 6.

Semi-infinite spin-1/2 chain, Eq. (3.1), with Δ = 1 and J = 1,
    H = -J Σ_{l≥0} (Sˣ_l Sˣ_{l+1} + Sʸ_l Sʸ_{l+1} + Δ Sᶻ_l Sᶻ_{l+1}).
Moments of the boundary spin at infinite temperature,
    <Sˣ_0(t) Sˣ_0> = Σ_k (-1)ᵏ M_2k t²ᵏ / (2k)!,
through order 24. They fix the continued-fraction coefficients Δ_1 to Δ_12 in the figure.
"""
import json
import glc

# The moment of order 24 involves spins up to twelve sites from the end.
chain = glc.model()
spins = [chain.add_spin(0.5) for _ in range(13)]
for a, b in zip(spins, spins[1:]):
    chain.add_exchange(a, b, [0], -1)

calc = glc.frequency_moments(chain, order=24)
calc.add_observable("Sx", glc.spin("x", site=spins[0]))
M = calc.run().frequency_correlation("Sx").real

with open("result.json", "w") as f:
    json.dump(M, f)
