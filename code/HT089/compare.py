"""Compare with Opechowski, Physica 4, 181 (1937), with errata in Physica 6, 1112 (1939).

With T for kT/J and per atom, the paper prints
    E       energy in units of J for fcc and hcp, Eq. (45)
    chiT    χT = 1 + 6/T + ... for fcc and hcp, Eq. (54)
    inverse 1/(χT) for simple cubic and diamond, p. 195
in powers of 1/T. The errata change the last term of the first two, to -15/8 and 2365/4.

GLC gives 2445/4 for the latter, as do Rushbrooke and Wood, Proc. Phys. Soc. A 68, 1161 (1955).
The errata correct five averages in Table II for the order of the factors, but not that of
(kl)(lm)(mk)(kp), a triangle with a tail. It is (5τ² - 2τ⁴)/3 instead of τ², with τ = tanh(μH/kT).
Its 960 terms per bond add the missing 20. E does not change, because τ = 0 without a field.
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
    series[lattice, "E"] = [Fraction(c) for c in run["energy"]]
    # χ starts at order β, so χT is the same series one power lower.
    chiT = [Fraction(c) for c in run["susceptibility"][1:]]
    # Solve χT × inverse = 1 order by order.
    inverse = [Fraction(1)]
    for n in range(1, len(chiT)):
        inverse.append(-sum(chiT[k]*inverse[n-k] for k in range(1, n+1)))
    series[lattice, "chiT"] = chiT
    series[lattice, "inverse"] = inverse

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual, status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
