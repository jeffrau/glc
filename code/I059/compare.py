import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "fd8dcf5bd6b21cd3d70248fd9a549a3d0485de7ecbce9c9d77143c9b140bd1f6"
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

import csv
import json
import math
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    key, n = row["model"], int(row["power"])
    _, phase, sample = key.split("_")
    j = int(sample) / 4
    # J = J′ = 1 and D = −1.2. Eq. (4) prints E_II,2 in its last denominator.
    a, b = 3.4 + 4*j, 4.4 + 3*j
    c, d, e = 5.4, 6.4 - j, 7.4
    if phase == "1":
        printed = [-1.7-j, 0, -1/a-j*j/b, 1/a**2+(j/d)**2]
    else:
        printed = [-2.2, 0, -1/c-j*j/(2*d)-1/(4*e), 1/c**2+j*j/(d*e)]
    assert abs(printed[n]-float(row["source"])) < 1e-14
    value = glc.Result(data[key]).energy.coefficients[n]
    # Each virtual pair on a phase-I J″ triangle has cost E_I,2.
    shift = (j/b)**2-(j/d)**2 if phase == "1" and n == 3 else 0
    row.update(same_phase=printed[n]+shift, same_phase_residual=value-printed[n]-shift)
    delta = value - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=value, residual=delta, status=status)

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
