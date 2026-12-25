"""Compare with Tang, arXiv:2608.03195 (2026), Eqs. (12)–(22), in powers of βJ.

The paper gives <ρρ'> for two topological charges, each the sum over two triangles.
They sit on the same plaquette, Eq. (15) (local), on plaquettes that share an edge,
Eq. (17) (edge), or a corner along either diagonal, Eq. (19) (rising) and Eq. (21) (falling).
Eq. (14) is the square of a single triangle. For an L × L square, Eqs. (12) and (22),
    χ_L = L² local + 4L(L-1) edge + 2(L-1)² (rising + falling).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for name, pairs in result.items():
    pairs = [[Fraction(c) for c in pair] for pair in pairs]
    series[name, "charge"] = [sum(c) for c in zip(*pairs)]
    if name == "local":
        series["triangle", "triangle"] = pairs[0]  # the first triangle with itself

# Coefficients of L², L and 1 in χ_L.
terms = list(zip(*(series[name, "charge"] for name in ("local", "edge", "rising", "falling"))))
series["L2", "fluctuation"] = [a + 4*e + 2*(r + f) for a, e, r, f in terms]
series["L1", "fluctuation"] = [-4*e - 4*(r + f) for a, e, r, f in terms]
series["L0", "fluctuation"] = [2*(r + f) for a, e, r, f in terms]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
