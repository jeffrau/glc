import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "233e3902e77496a2b2c94e446b963b22004128c621c9228549ae133246dda561"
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


"""Table I. P(3) in powers of J/T with Pauli matrices and zero field."""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f, open("comparison.csv", "w", newline="") as output:
    rows = csv.DictReader(f)
    writer = csv.DictWriter(output, rows.fieldnames + ["actual", "residual", "status"])
    writer.writeheader()
    for row in rows:
        n = int(row["power"])
        # Odd spin moments vanish. Each nearest pair contributes half of E/3.
        nn = Fraction(result["energy"][n])/3
        next_nn = Fraction(result["zz2"][n])
        actual = Fraction(int(n == 0), 8) + 4**n*(nn + next_nn/2)
        residual = actual - Fraction(row["source"])
        status = "match" if residual == 0 else "difference"
        writer.writerow(dict(row, actual=actual, residual=residual, status=status))
