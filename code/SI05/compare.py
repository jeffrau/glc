import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "84aae0c780c1a01b7e11ee05a37b33d06125f2d06d649c7b3c654563a1f5248a"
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


import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

results = []
for row in targets:
    name = row["model"]
    n = int(row["power"])
    if row["x"]:
        # Take exactly six exchange powers of χ/β, then use Eq. (17).
        a = data["thermal"][name][1:8]
        actual = (6*a[6]/a[5] - 4*a[4]/a[3] + 5*a[5]/a[4] - 3*a[3]/a[2])/4
    else:
        actual = data[name][n]/2
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row,actual=actual,residual=delta,status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
