import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "5cfbca9b84ceb006c96067cd4cbdc4636a37439b92044b9c6eee37a827de4ade"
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


"""Fig. 1 uses [denominator degree, numerator degree]."""
import csv, json
import glc

with open("result.json") as f:
    chi = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    beta = 1/(float(row["x"])*2.5*3.5)
    series = glc.Series(chi[row["model"]][1:]).reciprocal()
    assert len(series.coefficients) == 6
    den, num = (2,3) if row["observable"] == "B" else (3,2)
    value = glc.pade(series, num, den).evaluate(beta)/beta
    delta = value - float(row["source"])
    row.update(actual=value, residual=delta, status="match" if abs(delta)<=float(row["tolerance"]) else "mismatch")
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
