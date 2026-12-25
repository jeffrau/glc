"""Compare with Kotov, Oitmaa and Zheng, Phys. Rev. B 59, 11377 (1999), Eq. (17).

The leading change of the triplet energy caused by the dimerization is
    δω(k) = (δ²J²/J⊥) (cos k - 1).
GLC gives hopping amplitudes t_r over r rungs, with ω(k) = Σ_r t_r cos(kr). Here k is the
paper's momentum, defined with one rung per cell: moving by one rung and exchanging the legs
leaves H unchanged. The change is the difference between δ = 1/2 and δ = 0, divided by δ².
Shifting the ladder by one rung turns δ into -δ, so through third order δ² is the only power.

  constant        term without k, order (J/J⊥)²
  cosine          coefficient of cos k, order (J/J⊥)²
  change_at_zero  change of ω(k = 0) at order (J/J⊥)³. Sec. III A says that the first three
                  orders do not change ω(k = 0), so the reference value is zero.
                  GLC gives no change at this order for any k.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

uniform, dimerized = dict(result["0"]), dict(result["0.5"])
change = {r: [(x - y)/0.5**2 for x, y in zip(dimerized[r], uniform[r])] for r in uniform}

for row in reference:
    n = int(row["power"])
    if row["observable"] == "constant":
        calculated = change[0][n]
    elif row["observable"] == "cosine":
        calculated = change[1][n] + change[-1][n]
    else:
        calculated = sum(t[n] for t in change.values())
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
