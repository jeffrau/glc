"""Compare with Rushbrooke and Wood, Mol. Phys. 1, 257 (1958), Appendix II, p. 280.

The paper prints a_1 to a_6 in Eq. (4). With θ = kT/J and χ per site in units of g²β_B²/J,
    χθ = (S(S+1)/3) Σ_n a_n/θⁿ,  a_0 = 1.
The one mismatch, a_3 for bcc and S = 3/2, looks like a misprint of 5685.3333. The formulas for
1/χ in Sec. 5 give b_1 = -20, b_2 = 60 and b_3 = -256/3, and so a_3 = 17056/3 = 5685.3333.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    S = float(row["model"].split(",")[1])
    calculated = result[row["model"]][int(row["power"])] / (S*(S+1)/3)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
