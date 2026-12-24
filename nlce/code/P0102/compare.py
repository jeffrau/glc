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
    "reference.csv": "52910fba21b7d37d109b6a0837de8ac756bb92b534589dea1a4b76530bfe7df4"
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

import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

import numpy as np
from math import comb
with open("triangles.json") as f:
    spec = json.load(f)
sums = {}
for panel,job in spec["jobs"].items():
    increments = np.zeros((13,len(job["T"])),dtype=np.longdouble)
    weights = {}
    for key,g in spec["graphs"].items():
        v = np.array(data[panel][key],dtype=np.longdouble)
        for child,count in g["children"].items():
            v -= weights[child]*count
        weights[key] = v
        increments[g["order"]] += v*g["placements"]/6
    sums[panel] = increments.cumsum(axis=0)
results = []
for r in targets:
    p,n = r["model"],int(r["power"])
    j = spec["jobs"][p]["T"].index(float(r["x"]))
    v = sums[p][:,j]
    def euler(k):
        m = n-k+1
        return float(sum(comb(m,a)*v[k-1+a] for a in range(m+1))/2**m)
    actual = euler(2)
    other = euler(3)
    base = float(v[n])
    results.append(dict(r,actual=actual,residual=actual-float(r["source"]),
                        alternate=other,bare=base,status="ungraded"))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
