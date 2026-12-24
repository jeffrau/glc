import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "cad62a89053274d9d8a8b0300fcdcd27ad52cd2e523b610fe77fa01fa68f90b1"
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


"""Appendix C. Compare the Curie constant, Weiss temperature and mode degeneracy."""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
cases = {"Heisenberg": "1_0", "indirect_DM": "0_-1", "mixed": "1_-1"}
with open("reference.csv") as f, open("comparison.csv", "w", newline="") as output:
    rows = csv.DictReader(f)
    writer = csv.DictWriter(output, rows.fieldnames + ["actual", "residual", "status"])
    writer.writeheader()
    for row in rows:
        matrix = data[cases[row["model"]]]
        psi3, t1 = matrix[1][1], matrix[2][2]
        # The ratio cancels the overall scale of the conjugate field in Eq. (C2).
        values = {"curie": t1[1], "theta": t1[2]/t1[1], "psi3_minus_T1xy": psi3[2]-t1[2]}
        actual = values[row["observable"]]
        residual = actual - float(Fraction(row["source"]))
        status = "match" if abs(residual) <= float(row["tolerance"]) else "difference"
        writer.writerow(dict(row, actual=actual, residual=residual, status=status))
