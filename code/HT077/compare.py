import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "72a6af6ca478c3da971a6b1593d789802c4ecb92b617e03d24bcbc09975d6eda"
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


"""Tables I and III, plus the independent reading of Eq. (11) at K⁸."""
import csv
import json
from fractions import Fraction as F

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    lattice, obs, n = row["model"], row["observable"], int(row["power"])
    d = {"square":2, "cubic":3}[lattice]
    result = data[lattice]
    source = F(row["source"])
    if obs in ("response", "response_eq11"):
        # Cubic or square symmetry gives one diagonal and one off-diagonal.
        # For the weights in Eqs. (6)–(7), χ_D = d² χ_xx − χ_H.
        # χ_H/β is the second derivative of log Z per spin with respect to β.
        actual = d*d*result["chi_x"][n+1] - (n+1)*(n+2)*result["logZ"][n+2]
    else:
        actual = result[obs][n]
    residual = actual-float(source)
    row.update(actual=actual, residual=residual,
               status="match" if abs(residual)<=float(row["tolerance"]) else "outside")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
