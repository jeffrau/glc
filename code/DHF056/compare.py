"""Compare with Cabra, Honecker and Pujol, Phys. Rev. Lett. 79, 5126 (1997).

Coefficients of J/J' in units of J':
  rung_isotropic  spin gap of the two-leg ladder, Eq. (3)
  open3           ends hc1 and hc2 of the plateau at a third of the full magnetization for
                  three legs with open rungs, Eqs. (5) and (6), and the saturation field
  tube_even, odd  saturation field with periodic rungs, Eq. (7), here for N = 4 and N = 5:
                  2(J + J') for even N, (1 - cos(π(N-1)/N)) J' + 2J for odd N.
The paper says that Eq. (7) at N = 3 also holds for open rungs.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def critical_field(name, change):
    """Field at which a flip that changes Sᶻ by +1 or -1 costs no energy."""
    field = change*np.array(result[name]["excitation"])
    field[0] += result[name]["h"]
    return field

series = {
    # At h = 0 the gap is the field that ends the plateau at zero magnetization.
    ("rung_isotropic", "gap"): critical_field("two legs", 1),
    ("open3", "hc1"): critical_field("three legs, lower end", -1),
    ("open3", "hc2"): critical_field("three legs, upper end", 1),
    ("open3", "saturation"): critical_field("three legs, saturated", -1),
    ("tube_even", "saturation"): critical_field("ring of four, saturated", -1),
    ("tube_odd", "saturation"): critical_field("ring of five, saturated", -1),
}
# For odd N the J' term depends on N, so the reference names it separately.
series["tube_odd", "saturation N=5"] = series["tube_odd", "saturation"]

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

# Eq. (7) is exact and linear in J.
beyond = [abs(series[key][2:]).max() for key in series if key[1] == "saturation"]
print("Largest saturation term beyond first order:", max(beyond))
