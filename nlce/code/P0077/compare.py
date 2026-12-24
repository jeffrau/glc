import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d5ca19309217971c0da93dd5c3e43a430880ffacbeffa23981ea0803f9cab3c8"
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

from math import atan, degrees

with open("result.json") as f:
    orders = json.load(f)["orders"]
with open("reference.csv") as f:
    points = list(csv.DictReader(f))

for p in points:
    s = orders[p["power"]]
    # The two branches are e(x) and x e(1/x), with x = J/Γ.
    high = s["slope"]
    low = s["energy"] - high
    beta = degrees(abs(atan(low)) - abs(atan(high)))
    delta = beta - float(p["source"])
    status = "match" if abs(delta) <= float(p["tolerance"]) else "mismatch"
    p.update(actual=beta, residual=delta, status=status)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=points[0])
    writer.writeheader()
    writer.writerows(points)
