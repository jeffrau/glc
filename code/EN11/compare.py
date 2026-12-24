import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "9fe5a2d56f5b5b4c658ed91e03365f62eb9a3495c1aa1c49477b9e8e2e712e08"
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


"""Fig. 6. At maximum side 4, the fit in Eq. (33) has two orders and two parameters."""
import csv
import json
import math

with open("result.json") as f:
    corners = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

slopes = {a: (v3 - v4) / math.log(4/3) for a, v3, v4 in corners}
for row in rows:
    assert int(row["power"]) == 4
    actual = slopes.pop(float(row["x"]))
    residual = actual - float(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "outside"
    row.update(actual=actual, residual=residual, status=status)
assert not slopes

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
