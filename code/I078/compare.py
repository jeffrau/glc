"""Compare with Jimbo et al., hep-th/9502060, Section 4.2, p. 17.

The paper finds
    <σᶻ_1> = -1 + 8ε² + 8(5Γ² - 1)ε⁴ + O(ε⁶).
Here gm_n is the coefficient of Γᵐ εⁿ. Parallel neighbours appear only after an
antiparallel pair has flipped, and the last flip restores such a pair. So at most two
of four flips carry a factor Γ. A rotation by π/2 about z turns Γ into -Γ. The
coefficient of εⁿ is then g0_n + g2_n Γ² for n ≤ 4, and Γ = 0 and 1 determine it.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

g0 = result["Gamma=0"]
g2 = [b - a for a, b in zip(result["Gamma=0"], result["Gamma=1"])]
series = {"g0": g0, "g2": g2}

for row in reference:
    calculated = series[row["observable"][:2]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
