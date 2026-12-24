import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "e37713c3f70abbc5c3e354cb0f7e6b536bb275eae7667d5fc6d99dbc14c6de88"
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


"""Compare one corner per plaquette to the individual square markers."""
import csv
import json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

values = {(name, n, a): value for name, group in data.items() for n, a, value in group}
for row in rows:
    n = int(row["power"])
    assert row["observable"].endswith(f"ell={1 + n/2:.1f}")
    actual = values.pop((row["model"], n, float(row["x"])))
    residual = actual - float(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "outside"
    row.update(actual=actual, residual=residual, status=status)
assert not values

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
