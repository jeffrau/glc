import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d3bbc9fc4f94e868eb419ca56a085c2fb5f7bccc726119f26fc7215ff93302d4"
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


"""Raw and Padé [5,6] heat capacity at T/[S(S+1)] read from the figure axes."""
import csv
import json
from fractions import Fraction
import glc

with open("result.json") as f:
    heat = json.load(f)
fits = {}
for spin, values in heat.items():
    a = [float(Fraction(c)) for c in values]
    assert len(a) == 12
    fits[spin] = a, glc.pade(a, 5, 6)

with open("reference.csv") as f, open("comparison.csv", "w", newline="") as output:
    rows = csv.DictReader(f)
    writer = csv.DictWriter(output, rows.fieldnames + ["actual", "residual", "status"])
    writer.writeheader()
    for row in rows:
        spin = row["model"].split("=")[1]
        s = float(Fraction(spin))
        beta = 1/(s*(s+1)*float(row["x"]))
        a, fit = fits[spin]
        if "raw" in row["observable"]:
            actual = sum(c*beta**n for n, c in enumerate(a))
        else:
            actual = fit.evaluate(beta)
        residual = actual - float(row["source"])
        status = "match" if abs(residual) <= float(row["tolerance"]) else "outside"
        writer.writerow(dict(row, actual=actual, residual=residual, status=status))
