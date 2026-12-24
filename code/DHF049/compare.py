import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['reference'])
inventory = {
    "figure.csv": "0706523326a2b67e5bfbeb6ddfd4c583f392457fcaf90b125fe36ab0608ce20a"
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


def key(row):
    return (row['model'], row['observable'], int(row['power']))

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Check the sixth and seventh order energy curves."""
import json
import math
from fractions import Fraction

import glc

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)


def evaluate(label, x):
    theta, order = label.split("_")
    n = int(order)
    require(len(data[theta]) == 8, theta)
    a = glc.Series(data[theta][:n+1])
    # Restore the strength of the strong bonds after expanding in λ.
    scale = 1-2*x
    y = x/scale
    return scale*a.evaluate(y), n, dict(lower=scale*a.truncate(n-1).evaluate(y))


rows = []
for point in read_csv("figure.csv"):
    label = point["curve"]
    x, y, tol = (float(point[k]) for k in ("x", "reference", "tolerance"))
    value, order, details = evaluate(label, x)
    error = value - y
    require(math.isfinite(value) and tol > 0, point)
    units = abs(error)/tol
    rows.append(dict(**point, actual=value, residual=error, units=units,
                     status="match" if units <= 1 else "disputed", **details))
require(len(rows) == 1087, "Figure coverage changed")
write_csv("curve.csv", rows)
