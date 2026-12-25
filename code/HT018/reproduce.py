"""Burkard, Schneider and Sbierski, Phys. Rev. Lett. 136, 056501 (2026). Spin-1/2 Heisenberg chain.

    H = J Σ_i S_i·S_{i+1},  J = 1.
High-temperature series at wavevectors k = π/5 and π for the static susceptibility χ_k
of Sᶻ and for the odd moments of the dynamical structure factor S(k,ω), Eq. (6),
    M_n = ∫ dω ωⁿ S(k,ω) = Σ_r e^{ikr} <[...[[Sᶻ_0, H], H]..., H] Sᶻ_r>  (n commutators).
"""
import json
import glc

chain = glc.model()
spin = chain.add_spin(0.5)
chain.add_exchange(spin, spin, [1], 1)
wavevectors = {"chain k=π/5": 1/10, "chain k=π": 1/2}  # in units of 2π

# The order counts two powers of β that belong to the field, so 14 gives T χ_k through β¹².
calc = glc.high_temperature(chain, order=14, algorithm="abstract_graphs")
calc.add_expectation("Sz", glc.spin("z"))
calc.add_susceptibility("Sz", spatial=True)
result = calc.run()
data = {name: {"chi": result.susceptibility("Sz", momentum=[q]).coefficients, "M": {}}
        for name, q in wavevectors.items()}

# The paper stops at order 12 and counts each commutator as one order, so M_n is needed
# through β¹²⁻ⁿ. GLC takes order 2 or more.
for n in [1, 3, 5, 7, 9, 11]:
    calc = glc.high_temperature(chain, order=max(2, 12-n), algorithm="abstract_graphs")
    calc.add_frequency_moments({"Sz": glc.spin("z")}, powers=[n])
    result = calc.run(threads=8)
    for name, q in wavevectors.items():
        data[name]["M"][n] = result.frequency_moment("Sz", n, momentum=[q]).coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
