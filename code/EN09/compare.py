import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "5351dd71b4003535e52b685b633859b126946b640f299096ecc1244ec78aa2f6"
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


"""Successive even-power ratios of the cubic interface area series."""
import csv
import json
import math

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

ratios = {}
for phase, panel, start in [("high", "Fig. 2", 2), ("low", "Fig. 3", 4)]:
    for alpha in (2, 6, 10):
        a = data[phase][str(alpha)]
        # Fig. 3 uses x = h/(4J), so the coefficient of x^k gains 4^k.
        b = [v * (4**k if phase == "low" else 1) for k, v in enumerate(a)]
        leading = alpha / ((alpha - 1) * (16 if phase == "high" else 2025))
        assert math.isclose(b[start], leading, rel_tol=1e-12)
        for k in range(start + 2, len(a), 2):
            ratios[panel, f"alpha={alpha}", k] = b[k] / b[k-2]

for row in rows:
    actual = ratios.pop((row["model"], row["observable"], int(row["power"])))
    residual = actual - float(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "outside"
    row.update(actual=actual, residual=residual, status=status)
assert not ratios

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
