import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "67264a0698bba96e20ee2c41e6a3a6ad7736e1fe8ada29fc9f8d3be786ad8467"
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

import numpy as np
import math

with open("result.json") as f:
    energy = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# Bulk reference in Fig. 5, h=1. Midpoint quadrature of the exact band.
q = (np.arange(4096)+.5)*np.pi/4096
reference = {k:-float(np.mean(np.hypot(1-float(k)*np.cos(q),float(k)*np.sin(q))))
             for k in energy if k!="critical"}
reference["critical"] = -4/math.pi
for row in rows:
    k = "critical" if row["model"]=="critical" else row["x"]
    e = energy[k][int(row["power"])-1]
    x = abs(e/reference[k]-1)
    delta = x-float(row["source"])
    row.update(actual=x, residual=delta,
               status="match" if abs(delta)<=float(row["tolerance"]) else "mismatch")
with open("comparison.csv","w",newline="") as f:
    w = csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
