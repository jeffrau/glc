"""Tag, Boudiar, Mansour, Hafdallah, Bendjeroudib and Zaidi, Phys. Scr. 99, 065993 (2024),
arXiv:2112.14311. Spin-1/2 XXZ chain,

    H = -J Σ_k (Sˣ_k Sˣ_{k+1} + Sʸ_k Sʸ_{k+1} + Δ Sᶻ_k Sᶻ_{k+1}) - 2h Σ_k Sᶻ_k.
1. ln Z per site through β⁷ at J = 1, for five values of Δ and four of h.
2. The zero-field susceptibility through β¹⁰ for the four Δ of Fig. 3. The figure does not
   give J. Its curves fit J = -2, an antiferromagnet, and the usual susceptibility to a
   field coupled as -h Σ Sᶻ. Both are inferred from the curves.
"""
import json
from fractions import Fraction
import glc

def chain(J, Delta, h=0):
    model = glc.model(field=[0, 0, 2*h])
    site = model.add_spin(0.5)
    model.add_exchange(site, site, [1], [[-J, 0, 0], [0, -J, 0], [0, 0, -J*Delta]])
    return model

data = {"log Z": {}, "chi": {}}
for Delta in [0, Fraction(1, 4), Fraction(1, 2), 1, Fraction(-1, 2)]:
    for h in [0, Fraction(1, 4), Fraction(1, 2), 1]:
        calc = glc.high_temperature(chain(1, Delta, h), order=7, arithmetic="rational")
        data["log Z"][f"{Delta},{h}"] = calc.run().log_partition().coefficients_text

for Delta in [Fraction(1, 10), Fraction(2, 10), Fraction(3, 10), 1]:
    # The order counts two powers of β that belong to the field, so 11 gives χ through β¹⁰.
    calc = glc.high_temperature(chain(-2, Delta), order=11, arithmetic="rational")
    calc.add_observable("Sz", glc.spin("z"))
    data["chi"][str(Delta)] = calc.run().susceptibility("Sz").coefficients_text

with open("result.json", "w") as f:
    json.dump(data, f)
