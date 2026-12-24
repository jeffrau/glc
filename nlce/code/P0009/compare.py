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
    "reference.csv": "7ed406fcd52c11eaca204d0f7760987e217078aecd113108041e83d60d31e9e7"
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
import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

results = []
for row in targets:
    # At half filling particle-hole symmetry kills the covariance
    # with number, so Eq. (7) reduces to the grand-canonical heat.
    u = data[row["model"]]
    j = u["T"].index(float(row["x"]))
    increments = [v[j] for v in u["Cv"]]
    assert len(increments) == int(row["power"]) == 8
    sums = [math.fsum(increments[:i]) for i in range(1,9)]
    # Euler averages successive partial sums, keeping signed increments.
    # Six terms follow the caption. Five keep the same start as order nine.
    n = int(row["observable"][-1])
    actual = math.fsum(math.comb(n,k)*sums[7-n+k] for k in range(n+1))/2**n
    delta = actual-float(row["source"])
    status = "ungraded"
    if row["tolerance"]:
        status = "match" if abs(delta)<=float(row["tolerance"]) else "mismatch"
    results.append(dict(row,actual=actual,residual=delta,status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
