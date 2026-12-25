"""Compare with Zheng, Oitmaa and Hamer, Phys. Rev. B 52, 10278 (1995), Appendix.

The Appendix gives the moments I_n (energy), M_n (staggered magnetization) and R_n (state with
one reversed spin) as polynomials in x, for example I_4 = (18x² - 5x⁴)/4. reference.csv holds
their values for n ≤ 6 at four x, given in the model column. The power is n.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["observable"]][int(row["power"]) - 1]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
