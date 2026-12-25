"""Compare with Schofield and Bowers, J. Phys. A 14, 2163 (1981), Table 2.

The table lists the coefficients of Kⁿ in the heat capacity C = K² d²(ln Z)/dK² (c_n) and in
the susceptibility kTχ (b_n). Every column starts with 1.00000, although the paper does not
mention a normalization. The first terms per spin are
    kTχ = (<σ²> + <s²>)/2 = (1/4 + 2/3)/2 = 11/24,
    C = (z/2) <σ²> <s²> K² = (z/12) K²  with z neighbours,
so both series are divided by these. The entries c_2 and b_0 therefore test nothing.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for model, z in [("mixedsq2", 4), ("mixedsc2", 6), ("mixedbcc2", 8)]:
    series[model, "chi"] = [c / (11/24) for c in result[model]["T chi"]]
    series[model, "cv"] = [n*(n-1)*c / (z/12) for n, c in enumerate(result[model]["ln Z"])]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
