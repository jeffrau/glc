import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "adfb03f5f12f6f91dc51cbc4663531f5748056f25d7dbbc89a85a12f686dc904"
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


"""Compare the S=1/2 pyrochlore Padé [5,6] curves and Curie temperature."""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)["pyrochlore"]
fit, = (r for r in result["fits"]["approximants"] if (r["m"], r["n"]) == (5, 6))
p, q = fit["numerator"], fit["denominator"]
tc = 1/min(x for x, y in fit["poles"] if x > 0 and abs(y) < 1e-10)
# Match Q C - P to zero through beta^11, dropping the unused twelfth coefficient.
c = np.array(result["heat"][:12])
matrix = [c[k-6:k][::-1] for k in range(6, 12)]
den = np.r_[1, np.linalg.solve(matrix, -c[6:])]
num = np.convolve(den, c)[:6]
for series, a, b in [(result["chi"], p, q), (c, num, den)]:
    assert np.allclose(np.convolve(series, b)[:12], np.pad(a, (0, 6)), rtol=0, atol=2e-12)

with open("reference.csv") as f, open("comparison.csv", "w", newline="") as output:
    rows = csv.DictReader(f)
    writer = csv.DictWriter(output, rows.fieldnames + ["actual", "residual", "status"])
    writer.writeheader()
    for row in rows:
        beta = 1/(0.75*float(row["x"] or 1))  # T/[S(S+1)] on both curves
        if row["observable"].startswith("Fig 5"):
            actual = np.polyval(q[::-1], beta)/np.polyval(p[::-1], beta)
        elif row["observable"].startswith("Fig 8"):
            actual = np.polyval(num[::-1], beta)/np.polyval(den[::-1], beta)
        else:
            actual = tc
        residual = actual - float(row["source"])
        status = "match" if abs(residual) <= float(row["tolerance"]) else "difference"
        writer.writerow(dict(row, actual=actual, residual=residual, status=status))
