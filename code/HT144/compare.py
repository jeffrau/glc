"""Compare with Mason and Tucker, Solid State Commun. 33, 329 (1980), pp. 330-331.

The paper defines the sixth moment as (1/2ħ)⁶ Σ Γ⁶, so Γ⁶ is 2⁶ times GLC's moment. Between the
ends of a chain, with X = S(S+1)/3, G = J₊/J₀ and c₊, c₀ the fractions of intact bonds,
  diagram 2 (1-3)
    Γ_zz = 64 J₀⁶X³ {6(14X-1) G⁶c₊² + [-5(6X-1)c₀ + 4(9X-1)] G⁴c₊²c₀}
    Γ_xx = 64 J₀⁶X³ {3(4X-1) G⁶c₊² + [(78X-7)c₀ - (54X-11)] G⁴c₊²c₀ + 6(9X-1) G²c₊²c₀²}
  diagram 4 (1-4)
    Γ_zz = -1280 J₀⁶X⁴ G⁶c₊³
    Γ_xx = -1280 J₀⁶X⁴ G³c₊³c₀³.
For J₀ = 0 only the terms with G⁶ remain, since J₀⁶G⁶ = J₊⁶.
reference.csv has their values. The model "0.5,2,1,z,3,1/2,1/3" is S = 1/2, J₊ = 2, J₀ = 1,
Γ_zz, three bonds, c₊ = 1/2 and c₀ = 1/3.
"""
import csv
import json
from fractions import Fraction
from math import prod

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    *chain, p, p0 = row["model"].split(",")
    p, p0 = Fraction(p), Fraction(p0)
    # Average over the ways to dilute the chain. Each part of a bond is intact independently.
    average = 0
    for bonds, moment in result[",".join(chain)]:
        probability = prod((p if cp else 1 - p) * (p0 if c0 else 1 - p0) for cp, c0 in bonds)
        average += float(probability)*moment
    calculated = 2**6 * average

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
