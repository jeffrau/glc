"""Compare with Koga and Kawakami, Phys. Rev. B 61, 6133 (2000). Critical coupling at α = 0.

The text beside Fig. 5 gives J_c = 0.143 ± 0.006. The paper takes the fifth-order series of the
staggered susceptibility χ and of the gap at (π, π), and forms the [2/2] Padé approximant of
the logarithmic derivative. χ diverges and the gap vanishes as a power of J_c - J, so the
derivative of the logarithm has a pole at J_c. The estimate is the smallest positive pole.

The paper prints one number, not one for each quantity. "power" is the order of the series.
"""
import csv
import json
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    poles = glc.Series(result[row["observable"]]).dlog_pade(2, 2).poles
    calculated = min(p.real for p in poles if abs(p.imag) < 1e-10 and p.real > 0)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
