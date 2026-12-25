"""Compare with Bradley and Singh, arXiv:2108.05040v1, Table I.

The power n is that of K/D in E/D = Σ_n a_n (K/D)ⁿ. For D100 the table has only even powers and
its row m is n = 2m.
  energy      ground-state energy per spin over D, columns a_n (D111) and c_n (D100)
  occupation  probability that a spin is in one of its two excited states, columns b_n and d_n.
              It is the mean of the anisotropy term over D, which is ∂E/∂D at fixed K, so
              b_n = (1 - n) a_n.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    calculated = result[row["model"]][n]
    if row["observable"] == "occupation":
        calculated *= 1 - n
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
