"""Compare with Joshi, Coester, Schmidt and Vojta, Phys. Rev. B 91, 094404 (2015).

  E  ground-state energy per dimer over J, Eq. (93)
  t  hopping amplitudes in the triplet energy over J, Eq. (94), written as
     Ω(q) = Σ_r t_r exp(iq·r). "t 210" is the amplitude for r = (2, 1, 0).
Both are printed as polynomials in the dimension d and in γ_q = (1/d) Σ_n cos q_n. The
reference values are the coefficients of kⁿ and κ²ᵐ after setting d = 1, 2, 3 and multiplying
out the cosines.

Three energy terms disagree, k⁶, k⁷ and κ²k⁷ for d = 3. Each difference is eight times the
contribution of one closed loop of six dimers. The cubic lattice has 22 such loops per dimer.
The printed values need 30.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

kappa = np.array([0, 0.5, 0.75, 1])
powers = np.vander(kappa**2, increasing=True)  # 1, κ², κ⁴, κ⁶

series = {("dimer", "energy"): result["1D kappa=0"]["energy"]}
for d in "1D", "2D", "3D":
    runs = [result[f"{d} kappa={x:g}"] for x in kappa]
    # Each quantity as one row of coefficients of kⁿ per value of κ.
    samples = {"E": [run["energy"] for run in runs]}
    hopping = [{tuple(r): c for r, c in run["hopping"]} for run in runs]
    for r in set().union(*hopping):
        samples["t {}{}{}".format(*r)] = [h.get(r, [0]*6) for h in hopping]
    for name, values in samples.items():
        for m, coefficients in enumerate(np.linalg.solve(powers, values)):
            series[d, f"{name} kappa^{2*m}"] = coefficients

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
