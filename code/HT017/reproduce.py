"""Burkard, Schneider and Sbierski, Phys. Rev. B 113, 075102 (2026). Spin-1/2 Heisenberg chain.

    H = J Σ_i S_i·S_{i+1},  J = 1.
High-temperature series through order 12 for the Matsubara correlator of two spins at
distance d, Eq. (4),
    G_d(iν) = T ∫∫ dτ dτ' e^{iν(τ-τ')} <T Sᶻ_0(τ) Sᶻ_d(τ')>,  ν = 2πmT.
At ν = 0 this is the static susceptibility. For large ν the powers of 1/ν² have as coefficients
the odd frequency moments
    M_n(d) = <[...[[Sᶻ_0, H], H]..., H] Sᶻ_d>  (n commutators).
"""
import json
import glc

chain = glc.model()
spin = chain.add_spin(0.5)
chain.add_exchange(spin, spin, [1], 1)
distances = range(13)

# The order counts two powers of β that belong to the field, so 14 gives T χ through β¹².
# "abstract_graphs" calculates each distinct graph once, which suits these long chains.
calc = glc.high_temperature(chain, order=14, algorithm="abstract_graphs")
calc.add_expectation("Sz", glc.spin("z"))
calc.add_susceptibility("Sz", spatial=True)
result = calc.run(threads=8)
data = {"chi": [result.susceptibility_at("Sz", delta=[d]).real.coefficients
                for d in distances],
        "M": {}}

# The paper stops at order 12 and counts each commutator as one order, so M_n is needed
# through β¹²⁻ⁿ. GLC takes order 2 or more.
for n in [1, 3, 5, 7, 9, 11]:
    calc = glc.high_temperature(chain, order=max(2, 12-n), algorithm="abstract_graphs")
    calc.add_frequency_moments({"Sz": glc.spin("z")}, powers=[n])
    result = calc.run(threads=8)
    data["M"][n] = [result.frequency_moment_at("Sz", n, delta=[d]).real.coefficients
                    for d in distances]

with open("result.json", "w") as f:
    json.dump(data, f)
