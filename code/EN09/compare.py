"""Compare with Devakul and Singh, Phys. Rev. B 90, 054415 (2014), Figs. 2 and 3.

Only even powers appear in the entropy per area. The figures show the ratios
    r_n = a_n / a_{n-1},  a_n the coefficient of λ²ⁿ, against 1/(n + 1),
with λ = J/h in Fig. 2 (high field) and λ = h/4J in Fig. 3 (low field). x is 1/(n + 1).
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    alpha = row["observable"].split("=")[1]
    k = 2*round(1/float(row["x"]) - 1)  # a_n belongs to the power k = 2n
    if row["model"] == "Fig. 2":
        a = result["high field"][alpha]
        calculated = a[k] / a[k-2]
    else:
        # The series is in h/J = 4λ, so each power of λ² adds a factor 16.
        a = result["low field"][alpha]
        calculated = 16 * a[k] / a[k-2]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
