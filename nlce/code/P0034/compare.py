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
    "reference.csv": "a4a2fea1aa89bfb7840885f236b6f90177a0ca1a9a20651180a01dcfaa15ce35"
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


from math import cos, pi
import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

def disconnected(site_means):
    return sum(a*b for a,b in zip(site_means, site_means[2:]))

results = []
for row in targets:
    k, n = row["model"], int(row["power"])
    channel = {"f5a":"zz1", "f5b":"zz2", "f5d":"pm1", "f5e":"pm2"}[row["observable"]]
    x = data[k]
    actual = x[channel][n-1]
    if channel == "zz1":
        actual -= cos(pi/int(k))**2
    elif channel == "zz2" and k != "2":
        # The linked sum for contiguous intervals is F(n) - F(n-1).
        z = x["Z"]
        actual -= disconnected(z[str(n)]) - disconnected(z[str(n-1)])

    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
