import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "eae7b025a6b69861540b796a4af3797ee6036765fea835982602de5f9fd24466"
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
from decimal import Decimal, getcontext

getcontext().prec = 70
with open("result.json") as f:
    moments = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    channel, j, n = row["model"], row["observable"][1:], int(row["power"])
    raw = Decimal(moments[channel][j][n])
    value = raw * Decimal("1.5") * 3**(n//2)
    diff = value - Decimal(row["source"])
    row.update(actual=value, residual=diff, status="match" if abs(diff)<=Decimal(row["tolerance"]) else "mismatch")
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
