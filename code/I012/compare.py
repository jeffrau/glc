import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "cf4d27abcdf89a8a681f678448436f7f3745ef5c8147c21d75e0e2ec0dfcda06"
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


import csv
import json
import math
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

for r in rows:
    axis, degrees = r["observable"].split("_")
    d, n = map(int, degrees)  # Denominator degree printed first
    assert d+n == int(r["power"])
    name = r["model"]
    band, = data[name][int(axis == "y")]["branches"]
    assert band["derivative_status"] == "resolved" and max(map(abs, band["slope"])) < 1e-12
    # v² is the quadratic coefficient of the squared energy. Convert cycles to radians.
    v2 = glc.Series(band["energy"])*glc.Series(band["curvature"])
    scale = math.tau*(4 if name.startswith("1_") else 1)
    v = math.sqrt(v2.pade(n,d).evaluate(1))/scale
    error = v-float(r["source"])
    status = "match" if abs(error) <= float(r["tolerance"]) else "mismatch"
    r.update(actual=v, residual=error, status=status)

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
