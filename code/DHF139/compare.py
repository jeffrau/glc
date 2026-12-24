from fractions import Fraction
import math
import numpy as np
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "b5a2e4234486b78837162a1bb3e5f601952203a88e65e896d137810636a7978a"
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

normalized = [(np.array(e)+[-J/4+abs(h)/2,0,0])/I for I,J,h,e in data]
assert len(normalized)==4
for series in normalized[1:]:
    np.testing.assert_allclose(series, normalized[0], rtol=0, atol=2e-13)
values = {("energy",n):v for n,v in enumerate(normalized[0])}

for r in rows:
    v = float(values.pop((r["observable"],int(r["power"]))))
    if not math.isfinite(v):
        raise ValueError("Nonfinite coefficient")
    delta = v-float(Fraction(r["source"]))
    ok = abs(delta)<=float(r["tolerance"])
    r.update(actual=v, residual=delta, decision="inside" if ok else "outside")
assert not values
with open("comparison.csv","w",newline="",encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
