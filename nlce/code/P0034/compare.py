"""Compare with the NLCE points in Fig. 5 of Piroli et al., Phys. Rev. B 95, 054308 (2017).

  f5a, f5b   longitudinal correlation <σᶻ_i σᶻ_{i+d}> - <σᶻ>² for d = 1 and 2, Eq. (16)
  f5d, f5e   transverse correlation <σ⁺_i σ⁻_{i+d}> for d = 1 and 2
The column "model" is m in Θ = π/m, and "power" is the order l.

Appendix A explains how <σᶻ>² is removed. For d = 1 it is the exact cos²Θ, taken off after the
linked sum. For d = 2 the product <σᶻ_j><σᶻ_{j+2}> is taken off in each open chain before the
sum. In one dimension the sum through l sites is the whole chain of l sites minus that of l - 1.
"""
import csv
import json
from math import cos, pi

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run, l = result[row["model"]], int(row["power"])
    Theta = pi/int(row["model"])
    name = {"f5a": "zz1", "f5b": "zz2", "f5d": "pm1", "f5e": "pm2"}[row["observable"]]
    calculated = run[name][l-1]
    if name == "zz1":
        calculated -= cos(Theta)**2
    if name == "zz2" and "z" in run:  # At Θ = π/2 all <σᶻ_j> are zero.
        whole, shorter = [sum(a*b for a, b in zip(z, z[2:]))
                          for z in (run["z"][str(l)], run["z"][str(l-1)])]
        calculated -= whole - shorter

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
