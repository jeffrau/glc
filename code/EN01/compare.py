"""Table I, Eq. (6). Exact calculated minus printed coefficients in powers of β."""
from fractions import Fraction
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "46efb11cbf188b97b6b55471c5318f61333faf086cc90d9b33f3c9db9c2676fd"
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


with open("result.json") as f:
    data = json.load(f)
if set(data) != {"line", "corner"} or any(len(s) != 12 for s in data.values()):
    raise ValueError("Expected both series through order 11")

for row in rows:
    actual = Fraction(data[row["observable"]][int(row["power"])])
    residual = actual - Fraction(row["source"])
    inside = abs(residual) <= Fraction(row["tolerance"])
    row.update(actual=str(actual), residual=str(residual), status="match" if inside else "outside")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
