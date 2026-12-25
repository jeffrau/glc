"""Compare with Vidal, Dusuel and Schmidt, Phys. Rev. B 79, 033109 (2009), Eqs. (5) to (9).

  z       Eqs. (8) and (9) at h_x = 0, powers of h_z
  strong  Eqs. (5) and (6), powers of J
  mixed   Eq. (8), the coefficient of h_x² h_zⁿ⁻² (x2) or h_x⁴ h_zⁿ⁻⁴ (x4) at order n
The energies are per spin e₀, with two spins on the links of each vertex. The paper prints
exact fractions.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Each vertex comes with one plaquette, of energy -J = -1/2.
energy_z = [Fraction(c) for c in result["z"]["energy"]]
energy_z[0] -= Fraction(1, 2)
series = {("z", "e_link"): [e/2 for e in energy_z],
          ("z", "gap"): [Fraction(c) for c in result["z"]["gap"]],
          # A slice has six spins. The gap is the lowest of its branches.
          ("strong", "energy"): [e/6 for e in result["strong"]["energy"]],
          ("strong", "gap"): min(result["strong"]["gap"])}

# Every term with h_x and h_z spans at most four rows of vertices through order six. One of the
# two fields acts twice on the same link. The other also does so, or goes around a square. A
# term that spans s rows fits w - s + 1 times into a strip of w rows, so the strip with four
# rows minus the one with three counts each term once per vertex.
strips = result["mixed"]
ratio = np.array([float(r) for r in strips["4"]])  # h_x/h_z
for n in [4, 6]:
    energy = [(strips["4"][r][n] - strips["3"][r][n])/2 for r in strips["4"]]
    coefficients = np.polynomial.polynomial.polyfit(ratio**2, energy, n//2)
    for k in range(1, n//2):
        series.setdefault(("mixed", f"x{2*k}"), {})[n] = coefficients[k]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = float(calculated - Fraction(row["source"]))
    row.update(actual=float(calculated), residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
