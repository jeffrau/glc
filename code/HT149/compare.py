"""Compare with Kawasaki and Tahir-Kheli, phys. stat. sol. (b) 85, 707 (1978), Eqs. (4), (5), (11), (12).

The second and fourth moments of Sˣ and Sᶻ are printed as functions of X = S(S+1)/3, I₊, α, the
number of neighbours ζ and Σ_1 = Σ_δ exp(ik·δ). For example, with independent dilution,
    ω²_k(z) = 8X²I₊² p₊ (ζ - Σ_1),   ω²_k(x) = 4X²I₊² [(p₀α² + p₊) ζ - 2p₀p₊α Σ_1].
These are what GLC calculates. Nothing is converted.

reference.csv has the values for a chain, ζ = 2 and Σ_1 = 2 cos ka, with S = 1/2, I₊ = 1 and
all concentrations 1/2. The model "shared,0.5,1" is Eqs. (4) and (5) with α = 1/2 and ka = π/2,
and "independent" is Eqs. (11) and (12). The last number counts ka in steps of π/2.
"power" is the moment.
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
