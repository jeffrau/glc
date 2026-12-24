import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "ff3722273d4034d315ce027a40715988a61c3ea165cc5bad773a3908e4231b19"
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


from fractions import Fraction
import json
import numpy as np

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    refs = list(csv.DictReader(f))

# A coefficient of β^n is a polynomial of total degree at most n in x and x_cyc.
assert len(data) == 30
values = {}
for observable, powers in [("4Tchi", range(5)), ("16C", range(2, 7))]:
    for n in powers:
        terms = [(i, j) for i in range(n+1) for j in range(n+1-i)]
        basis = np.array([[x**i * y**j for i, j in terms] for x, y, z, chi in data])
        v = np.array([4*chi[n+1] if observable == "4Tchi" else 16*n*(n-1)*z[n]
                      for x, y, z, chi in data])
        c, _, rank, _ = np.linalg.lstsq(basis[:-2], v[:-2], rcond=None)
        assert rank == len(terms)
        assert np.max(abs(basis @ c - v)) < 2e-10  # Includes both holdout points.
        for (i, j), term in zip(terms, c):
            values[f"{observable} {i}{j}", n] = float(term)

with open("comparison.csv", "w") as f:
    out = csv.DictWriter(f, fieldnames=[*refs[0], "actual", "residual", "status"])
    out.writeheader()
    for row in refs:
        value = values.pop((row["observable"], int(row["power"])))
        diff = value - float(Fraction(row["source"]))
        status = "match" if abs(diff) <= float(row["tolerance"]) else "mismatch"
        out.writerow(dict(row, actual=value, residual=diff, status=status))

# The electronic series sets the other monomials at these powers to zero.
assert len(values) == 16 and all(abs(v) < 2e-10 for v in values.values())
