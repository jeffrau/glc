import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "e0b184cd8e161c63d84f5b4dde066bad2a6ec24d47c30711bf6ed592abdea815"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


"""Eq. (41). Remove the three bond factors and expand in the loop fugacity x."""
import csv, json
from fractions import Fraction as F
z = json.load(open("result.json"))
assert len(z) == 13
p = [F(0)] * 13
for c in reversed(z[1:]):
    p[0] += F(c)
    p = [sum((p[n-k]/F(k) for k in range(1,n+1,2)), F(0)) for n in range(13)]
for n in range(2,13,2):
    p[n] -= F(3,n)  # 3 log cosh(atanh x)
assert all(p[n] == 0 for n in range(13) if n not in (6,10,12))
rows = list(csv.DictReader(open("reference.csv")))
with open("comparison.csv","w") as f:
    w = csv.DictWriter(f, list(rows[0]) + ["actual","residual","status"])
    w.writeheader()
    for row in rows:
        value = p[int(row["power"])]
        err = value - F(row["source"])
        w.writerow(dict(row, actual=value, residual=err, status="mismatch" if err else "match"))
density = sum(n*c/F(2)**n for n,c in enumerate(p))
print("Occupied bonds per cell", density, "b magnetization", 3-2*density)
