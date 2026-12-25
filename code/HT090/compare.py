"""Compare with Rushbrooke and Wood, Proc. Phys. Soc. A 68, 1161 (1955).

With θ = kT/J and χ in units of Nβ²/J, Eqs. (4) and (5) are
    χθ = 1 + Σ a_n/θⁿ,   1/(χθ) = 1 + Σ b_n/θⁿ,
and Table 2 lists a_n and b_n. The energy per site is E = E_0 + J Σ E_n/θⁿ, Eq. (10). The paper
gives E_n in terms of the coordination number and the numbers of triangles, squares and
pentagons on a bond. reference.csv holds the values for the lattices of Table 1.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for lattice, run in result.items():
    # The moment is σᶻ = 2Sᶻ, so χ is four times that of Sᶻ. It starts at order 1/θ.
    a = [4*Fraction(c) for c in run["susceptibility"][1:]]
    # Solve (Σ a_n/θⁿ)(Σ b_n/θⁿ) = 1 order by order.
    b = [Fraction(1)]
    for n in range(1, len(a)):
        b.append(-sum(a[k]*b[n-k] for k in range(1, n+1)))
    series[lattice, "a"] = a
    series[lattice, "b"] = b
    series[lattice, "E"] = [Fraction(c) for c in run["energy"]]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual, status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
