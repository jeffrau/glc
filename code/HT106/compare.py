"""Bulk and surface terms of open Heisenberg chains, Tables 1–2."""
from fractions import Fraction
from math import factorial
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "146277a341474c269670ef1cdcf547def558f8dd19f0489c4e447a16947a1949"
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

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values = {}
for spin, n in [("0.5", 10), ("1", 9)]:
    for observable, quantity in [("chi", "susceptibility"), ("heat", "heat_capacity_over_kB")]:
        bulk = data[f"{spin},0"][quantity + "_per_site"]["coefficients"]
        chain = data[f"{spin},{n}"][quantity + "_per_cell"]["coefficients"]
        for i in range(n if observable == "chi" else 10):
            j = i + int(observable == "chi")
            factor = factorial(i if observable == "chi" else max(i - 2, 0))
            values[spin, observable + "_bulk", i] = float(Fraction(bulk[j]) * factor)
            values[spin, observable + "_surface", i] = float(
                (Fraction(chain[j]) - n * Fraction(bulk[j])) * factor
            )

comparisons = []
for row in rows:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=comparisons[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(comparisons)
