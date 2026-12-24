import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "5152caa22b2a22066aaced695acba40c2bafd9c0f253ac64e1ccc2b2fb269bb6"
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

import math
with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

results = []
for row in targets:
    raw = data[row["model"]]
    index = raw["input"]["expansion"]["state"]["times"].index(float(row["time"]))
    n = int(row["power"])
    assert n <= raw["computed_order"]
    terms = [next(a for a in order if a["quantity"] == "mean" and a["a"]==0)["values"][index][0]
             for order in raw["increments"][:n]]
    actual = abs(terms[-1]) if row["transform"] == "abs_increment" else sum(terms)

    if row["transform"] == "connected":
        product = [next(x for x in order if x["quantity"]=="mean" and x["a"]==1)
                   for order in raw["increments"][:n]]
        actual -= sum(x["values"][index][0] for x in product)
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
