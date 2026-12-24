import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "4e1e93160e0fa08ba499fb88915bcf85b713d32336cfed2dd5d803e765d74e3c"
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


"""Tucker, Eqs. (5)–(7), (20)–(24), (46) and (47)."""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

values = {}
for model, series in data.items():
    if model.count(",") == 1:
        for row in series:
            i,j,k = sorted(map(abs, row["delta"]), reverse=True)
            assert not k
            # Group both signs of each nonzero displacement into its cosine.
            value = row["coefficients"][6][0] * 2**((i>0)+(j>0))
            key = model, f"{i}{j}", 6
            assert abs(values.setdefault(key, value)-value) < 2e-12
    else:
        label, axis = model.rsplit(",", 1)
        for n in (2,4):
            values[label, axis, n] = series[n//2]

assert len(values) == len(rows)
for row in rows:
    actual = values.pop((row["model"], row["observable"], int(row["power"])))
    diff = actual - float(Fraction(row["source"]))
    status = "match" if abs(diff) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=actual, residual=diff, status=status)
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
