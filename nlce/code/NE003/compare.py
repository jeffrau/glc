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
    "reference.csv": "76bd3f1a7c1accc14c7da9c43a4b90686bb5ca77d7939143425f009dda899328"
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

xx = data["xx"]
assert abs(2*xx[0]-.5) < 2e-9 and len(xx)==14
results = []
for row in targets:
    x = float(row["x"])
    if row["observable"] == "profile":
        # The abscissa is k/π. Include both senses of every nonzero separation.
        actual = 2*xx[0]+4*sum(v*math.cos(math.pi*x*j) for j,v in enumerate(xx) if j)
    else:
        j = data["T"].index(x)
        # The initial mean of every random field term vanishes on each interval.
        after = []
        for K,U,E in zip(data["K"],data["U"],data["energy"]):
            assert abs(.5*K[j]+2.5*U[j]-E[j]) < 2e-9
            after.append(K[j]+2*U[j])
        assert len(after)==14
        actual = abs(after[-1]/math.fsum(after))
        assert abs(actual-abs(math.fsum(after[:-1])/math.fsum(after)-1)) < 2e-13
    delta = actual-float(row["source"])
    status = "match" if abs(delta)<=float(row["tolerance"]) else "mismatch"
    results.append(dict(row,actual=actual,residual=delta,status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
