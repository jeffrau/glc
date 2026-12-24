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
    "reference.csv": "2ba43eca3c663fa1b5ebbdfe0ef97470ae51f9c5690a2150a95f316246374c9e"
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


import json, csv
with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

with open("models.json") as f:
    jobs = json.load(f)

def evaluate(name,quantity,n,t):
    j = jobs[name]["temperatures"].index(t)
    y = data[name][str(n)][j]
    if quantity=="inverse":
        return 1/(.0039+.37514809612095706*y)
    return 8.31446261815324*y

results = []
for row in targets:
    actual = evaluate(row["model"],row["observable"],int(row["power"]),float(row["x"]))
    delta = actual-float(row["source"])
    results.append(dict(row,actual=actual,residual=delta,
                        status="match" if abs(delta)<=float(row["tolerance"]) else "mismatch"))
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
