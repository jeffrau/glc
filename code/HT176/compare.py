"""Compare with Bühler et al., Phys. Rev. B 67, 134428 (2003), Eq. (14) and the electronic coefficients.

Susceptibility and specific heat per spin, as series in β = J⊥/T, x = J∥/J⊥ and xcyc = Jcyc/J⊥:
    4Tχ = Σ a_nlr βⁿ xˡ xcycʳ,  16C = Σ c_nlr βⁿ xˡ xcycʳ.
Eq. (14) prints the first orders. The authors' file prb-67-134428.data has Tχ and C through β¹⁰,
here multiplied by 4 and 16. In reference.csv "16C 21" is the term x² xcyc and "power" is n.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# χ has one more power of 1/T than Tχ, and C = β² ∂²(log Z)/∂β².
series = {("4Tchi", n): [4*run["susceptibility"][n+1] for run in result] for n in range(5)}
series |= {("16C", n): [16*n*(n - 1)*run["log_partition"][n] for run in result] for n in range(2, 7)}

# Fit every order to a polynomial of degree n in x and xcyc.
coefficients = {}
for (quantity, n), values in series.items():
    powers = [(l, r) for l in range(n+1) for r in range(n+1-l)]
    terms = [[run["x"]**l * run["xcyc"]**r for l, r in powers] for run in result]
    fit = np.linalg.lstsq(terms, values)[0]
    for (l, r), value in zip(powers, fit):
        coefficients[f"{quantity} {l}{r}", n] = value

for row in reference:
    calculated = coefficients.pop((row["observable"], int(row["power"])))
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")
print("largest coefficient of a term absent from the paper:", max(map(abs, coefficients.values())))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
