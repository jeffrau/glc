import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "6aee4dd0e6b617b6fdeb4474f73ca5d82b606e5ff48a98e46ccdc07bb7445b47"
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


"""Entropy per spin as bare polynomials in e and as functions of T."""
import csv
import json
from fractions import Fraction
from math import log

with open("result.json") as f:
    result = json.load(f)

with open("reference.csv") as f, open("comparison.csv", "w", newline="") as output:
    rows = csv.DictReader(f)
    writer = csv.DictWriter(output, rows.fieldnames + ["actual", "residual", "status"])
    writer.writeheader()
    for row in rows:
        n, x = int(row["power"]), float(row["x"] or 1)
        if n == 2:
            actual = 2*result["logz"][2]
        else:
            a = result["entropy"][:n+1]
            assert len(a) == n+1
            e = x
            if row["observable"].endswith("temperature"):
                # Invert T=1/s'(e) on the branch shown in Fig. 2.
                lo, hi = -0.91, 0.0
                for _ in range(48):
                    e = (lo+hi)/2
                    slope = sum(k*a[k]*e**(k-1) for k in range(1, n+1))
                    if slope > 1/x:
                        lo = e
                    else:
                        hi = e
            actual = sum(c*e**k for k, c in enumerate(a))/log(2)
        residual = actual - float(Fraction(row["source"]))
        status = "match" if abs(residual) <= float(row["tolerance"]) else "difference"
        writer.writerow(dict(row, actual=actual, residual=residual, status=status))
