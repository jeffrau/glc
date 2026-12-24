import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "b101b4af7963a721f7823edc1c9883d1fe82de9c8fde672c61b6e2194651ee8f"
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


"""Diagrams 2 (1–3) and 4 (1–4), pp. 329–331."""
import csv
import json
from fractions import Fraction
from math import fsum, prod

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    fields = row["model"].split(",")
    p, q = map(Fraction, fields[5:] or ("1","1"))
    values = data[",".join(fields[:5])]
    def weight(bonds):
        if len(values) == 1:
            return 1
        return prod((p if a else 1-p)*(q if b else 1-q) for a,b in bonds)
    # The source sums directed bonds, doubling the exchange in every commutator.
    actual = 64 * fsum(float(weight(bonds))*value for bonds,value in values)
    diff = actual - float(Fraction(row["source"]))
    status = "match" if abs(diff) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=actual, residual=diff, status=status)

with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
