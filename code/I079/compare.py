"""Compare with Jimbo et al., hep-th/9411112, Appendix B.1, Eqs. (B.3)-(B.5).

The paper normalizes the ground state so that the Néel path φ has amplitude one,
    |0>_B = |φ> + Σ_n εⁿ Σ_Y c_n(Y) |Y>,
and prints c_1, c_2 and c_3. result.json has c_Y c_φ/<ψ|ψ> for each path Y, and c_φ²/<ψ|ψ>
under the empty name. Their ratio is c_Y/c_φ.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def divide(a, b):
    """Power series a/b."""
    c = []
    for n in range(len(a)):
        c.append((a[n] - sum(c[j]*b[n-j] for j in range(n))) / b[0])
    return c

for row in reference:
    path = row["model"].removeprefix("walls_").replace("_", ",")  # walls_3_1 is |3,1>
    calculated = divide(result[path], result[""])[int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
