"""Compare with Tahir-Kheli and Kawasaki, phys. stat. sol. (b) 79, 413 (1977), Eqs. (4) and (5).

The second and fourth moments of Sˣ and Sᶻ are printed as functions of m, X = S(S+1)/3, J₊, Δ,
the number of neighbours ζ and γ_K, the average of exp(iK·δ) over the neighbours. For example,
    ω²_K(z) = 8ζ (J₊mX)² (1 - γ_K),   ω²_K(x) = 4ζ (J₊mX)² (1 + Δ² - 2Δγ_K).
These are what GLC calculates. Nothing is converted.

reference.csv has the values for S = 1/2 and J₊ = 1. The model "3,fcc,0.5,1" is m = 2/3, fcc,
Δ = 1/2 and K = b1/4, with b1 a primitive reciprocal lattice vector. "power" is the moment.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"] + "," + row["observable"]][row["power"]]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
