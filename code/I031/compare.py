import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "45e4ceb6ed37137c42524cbb0aac6945d1c655c39b2d6a10fc3ee1336d66de3b"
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
from fractions import Fraction as F
import numpy as np
data = json.load(open("result.json"))
rows = list(csv.DictReader(open("reference.csv")))

# Group rotated and reflected displacements. Table I sums each orbit.
groups = {}
for (x,y,z),series in data:
    assert z==0 and len(series)==10
    a,b = sorted((abs(x),abs(y)),reverse=True)
    if a:
        groups.setdefault(f"S_{a}_{b}",[]).append(series)
assert len(groups)==29 and len(data)==181
for key, orbit in groups.items():
    assert np.allclose(orbit, orbit[0], atol=2e-13,rtol=0)

with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    out.writeheader()
    for row in rows:
        m, o, n = row["model"], row["observable"], int(row["power"])
        a = float(sum(v[n] for v in groups[o]))
        diff = a-float(F(row["source"]))
        assert np.isfinite(a)
        out.writerow(dict(row,actual=a,residual=diff,status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
