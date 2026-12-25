"""Compare with Tandon et al., Phys. Rev. B 59, 396 (1999).

Energy ω(k) of a spin wave above the plateau. Three legs, with J' = 1:
    (23)  J (cos k - 1/2 + 29J/72) + h - 3/2 - J/2 - 29J²
    (25)  J (cos k - 1/2 + 29J/72) + J² (2/9 - (5/18) cos 2k) - (h - 3/2 - J/2 - 29J²/72)
    (29)  h + (J - J²/9)(cos k - 1) + (8J²/27)(1 - cos 2k)
    (33)  h - 3/2 - J + J cos k,  triangular rungs, to first order in J
Two legs:
    (39)  h - 1 - J1 - J2 - J1²/2 + (J2 - J1) cos k + (J1²/2) cos 2k
    (41)  -h + 1 + (3/4)(J1 - J2)² - J1² + (J2 - J1 - J1²) cos k - (1/4)(J1 - J2)² cos 2k
Eq. (27), spin densities ⟨Sᶻ⟩ and correlations ⟨SᶻSᶻ⟩ and ⟨S⁺S⁻⟩ of neighbours along a leg,
on the plateau with magnetization 1/2 per rung, to first order in J.

In the reference file "cos1 J1" at power 2 is the coefficient of J1² cos k, and "base" is the
constant at the field of the calculation: h = 1.75, 1.25, 0.25, 1.75, 1.25 and 0.75 in the
order above.

One value disagrees, the constant J² term of Eq. (23), where the paper prints 29J²/J' in the
last bracket. Eq. (21), from which it follows, has 29J²/(72J'). With that the J² terms cancel,
as GLC finds, and as they must to give the field h = 3J'/2 + 2J of Eq. (24).
"""
import csv
import json
import numpy as np
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def harmonics(energy):
    """Coefficients of 1, cos k and cos 2k, from the energies at k = 0, π/2 and π.

    A term of second order moves the changed rung by at most two, so there is no cos 3k.
    """
    at_0, at_half_pi, at_pi = np.array(energy)
    return {"cos0": (at_0 + 2*at_half_pi + at_pi)/4,
            "cos1": (at_0 - at_pi)/2,
            "cos2": (at_0 - 2*at_half_pi + at_pi)/4}

series = {}
for equation in ["23", "25", "29", "33"]:
    for wave, values in harmonics(result[equation]).items():
        series[equation, f"{wave} J"] = values
for equation in ["39", "41"]:
    J1, J2, both = [harmonics(result[f"{equation} {name}"]) for name in ("J1", "J2", "both")]
    for wave in J1:
        series[equation, f"{wave} base"] = J1[wave]
        series[equation, f"{wave} J1"] = J1[wave]
        series[equation, f"{wave} J2"] = J2[wave]
        # What the two couplings give together beyond their separate terms.
        series[equation, f"{wave} J1J2"] = both[wave] - J1[wave] - J2[wave]
# For a real ground state ⟨S⁺S⁻⟩ = ⟨SˣSˣ⟩ + ⟨SʸSʸ⟩, the operator given to GLC.
for name in ["z1", "z2", "zz1", "zz2", "pm1", "pm2"]:
    series["ladder", name] = result[name]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
