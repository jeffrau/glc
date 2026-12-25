"""Compare with Gelfand, Solid State Commun. 98, 11 (1996), the dispersion after Eq. (11).

The paper reports agreement through λ¹¹ with the known result
    ε(q) = (1 + 2λ cos q + λ²)^(1/2) = Σ_r t(r) exp(iqr).
The reference values are the coefficients of λⁿ in t(r). From
ε = (1 + λ exp(iq))^(1/2) (1 + λ exp(-iq))^(1/2) they are binom(1/2, (n+r)/2) binom(1/2, (n-r)/2).

This formula does not have the conventions of Eq. (9), for which the energy is
    2 (1 - 2λ cos q + λ²)^(1/2).
At λ = 0 a flipped spin costs 2, as the paper says after Eq. (9), and the ferromagnetic
coupling puts the minimum at q = 0. The two agree if the energy is in units of 2 and q is
measured from π. Both are inferred here from Eq. (9). The paper does not mention them.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    r = row["observable"][2:-1]  # from "t(r)"
    # Moving q by π gives the factor (-1)^r.
    calculated = (-1)**int(r) * result[r][int(row["power"])] / 2
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
