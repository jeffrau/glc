"""Compare with Domb and Wood, Phys. Lett. 8, 20 (1964), Eqs. (5)-(8), for the chain.

The paper writes, per spin,
    ln Z = ln 2 + Σ e_l (βJ)ˡ/l!,   kT χ/m² = 1 + Σ j_l (βJ)ˡ/(2ˡ l!),
and gives e_8, e_9, j_7 and j_8 in terms of the coordination number σ + 1 and the numbers
p_nx of closed graphs. The chain has σ = 1 and no closed graphs.

Both j_l disagree, by a factor 2ˡ. The printed j_7 and j_8 do not fit the factor 2ˡ in Eq. (7)
and the J of Eq. (1). For large σ, mean-field theory gives kT χ/m² = 1/(1 - σβJ). So j_l
should begin with 2ˡ l! σˡ, but the paper has 5040 σ⁷ = 7! σ⁷ and 40320 σ⁸ = 8! σ⁸.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    l = int(row["power"])
    if row["observable"] == "e":
        calculated = factorial(l) * Fraction(result["log Z"][l])
    else:  # χ starts at β, so kT χ at order l is the coefficient l + 1.
        calculated = 2**l * factorial(l) * Fraction(result["chi"][l+1])
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
