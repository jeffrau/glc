import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d1f4c83081cb8de8cf2e01c1c040b5ce9c56d93094a12bc3f83d572a70a2641d"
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


"""Tables 1 and 2 use exponential generating series."""
import json, csv
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    n = int(row["power"])
    energy, chi = data[row["model"]]
    if row["observable"] == "log_partition":
        a = -Fraction(energy[n-1])*factorial(n-1)
    else:
        a = 4*Fraction(chi[n+1])*factorial(n)
    assert a.denominator == 1
    diff = a - int(row["source"])
    row.update(actual=a, residual=diff, status="mismatch" if diff else "match")
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
