import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "24a0a3014fa99d5ae7adaeb4fda63676f791fe98a1d5ccbcde6337c1013a8ebb"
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
with open("temperatures.json") as f:
    T = json.load(f)
results = []
for r in targets:
    n = int(r["power"])
    j = T.index(float(r["temperature"]))
    heat = r["observable"]=="heat"
    seq = [0]+[v[j]*(8.31446261815324 if heat else 1) for v in data[int(heat)]]
    def euler(a):
        return sum(math.comb(n-a,k-a)*seq[k] for k in range(a,n+1))/2**(n-a)
    bare = r["observable"]=="energy"
    actual = seq[n] if bare else euler(4)  # First partial sum inferred from the Euler curves.
    delta = actual-float(r["source"])
    status = "match" if abs(delta)<=float(r["tolerance"]) else "mismatch"
    results.append(dict(r,actual=actual,residual=delta,status=status,
                        start1="" if bare else euler(1),start2="" if bare else euler(2),
                        start0="" if bare else euler(0)))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
