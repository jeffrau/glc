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
    "reference.csv": "22dbcc2a35f6a285183498ade78ed20649b943a8d51779daa0904f597cbd0599"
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

import math
with open("triangles.json") as f:
    kagome = json.load(f)
results = []
for row in targets:
    i = kagome["T"].index(float(row["x"]))
    terms, bulk = [], []
    for name,graph in kagome["graphs"].items():
        # Signed embedding counts include all proper subtractions through this order.
        c = graph["prefix"][row["power"]]
        energy, z = data[name]
        terms.append(-c * (graph["baseline"]*energy[i] + 3*z[i])/9)
        bulk.append(-2*c*energy[i]/3)
    actual = math.fsum(terms)
    results.append(dict(row,actual=actual,residual=actual-float(row["source"]),
                        all_oxygens=math.fsum(bulk),status="ungraded"))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
