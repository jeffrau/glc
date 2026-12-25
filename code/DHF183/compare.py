"""Compare with Fouet et al., Phys. Rev. B 73, 214405 (2006), at J = 5/8.

"power" is the power of δJ, or of δJ/J for the last quantity.
  spinon_C                   shift C δJ² of the spinon energy, Eq. (B3)
  spinon_C_decimal           C = -2.026, printed in the text before Eq. (15) and after Eq. (B3)
  inverse_magnon_mass        1/m*, Eq. (C7)
  magnon_condensation_field  change of the field H_c1 where magnons condense, Eq. (C11)
  vacuum_energy_per_rung     Eq. (C9)
  staggered_amplitude        factor 1 - (δJ/J)² in the staggered magnetization, Eq. (E4)
Equations (B3), (C7) and (C9) depend on J. The reference values are taken at J = 5/8.
Eq. (B3) gives C = -3071/1496 = -2.0528. The printed -2.026 contradicts it and does not agree.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# For δJ > 0 a magnon has the energy 1 - H + δJ cos k + δJ² (A + B cos 2k), lowest at k = π.
# The ring of four rungs has k = π, ±π/2 and 0, in order of energy.
bottom, middle, top = sorted(result["magnon"], key=lambda energy: energy[1])
B = (bottom[2] - middle[2])/2

calculated = {
    ("spinon_C", 2): result["spinon"][2],
    ("spinon_C_decimal", 2): result["spinon"][2],
    ("inverse_magnon_mass", 1): -bottom[1],  # the second derivative of cos k at k = π
    ("inverse_magnon_mass", 2): -4*B,  # the second derivative of B cos 2k
    ("magnon_condensation_field", 2): bottom[2],
    ("vacuum_energy_per_rung", 2): result["ring"][2]/4,
    ("staggered_amplitude", 2): result["Sz"][2]/result["Sz"][0],
}

for row in reference:
    value = calculated[row["observable"], int(row["power"])]
    residual = value - float(Fraction(row["source"]))
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
