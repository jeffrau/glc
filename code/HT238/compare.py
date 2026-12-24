import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "11b9acc1293759c6e9e40ec4938ffd378e3c58c686ae7fb0b43f8431531bd7de"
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


"""Appendix A, Eqs. (A1)–(A8), pp. 11–13. W per rung at fixed parameters."""
import csv
from fractions import Fraction
import json
from math import log

with open("result.json") as f:
    data = json.load(f)

# Check the leading −ln(9)/β, then compare W₀ to W₆ at the same power of β.
values = {}
for model, series in data.items():
    assert len(series) == 8 and abs(series[0] - log(9)) < 2e-13
    for n in range(7):
        values[model, "W", str(n)] = -series[n+1]

with open("reference.csv", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len(values) == 63

for row in rows:
    actual = values.pop((row["model"], row["observable"], row["power"]))
    residual = actual - float(Fraction(row["source"]))
    status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=actual, residual=residual, status=status)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
