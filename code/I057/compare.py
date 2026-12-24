import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "6b7cc9ddf636cc7c90c8eebd665240e3231116fb8f3eef061833fa88dbc0e42c"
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


import csv
import json
import math
from fractions import Fraction
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

bands = {}
for g in (25,45):
    result = glc.Result(data[f"primitive_{g}"])
    # The triangular edge midpoint is (0, 1/2) in primitive reciprocal cycles.
    point, = result.band_branches([[0, .5]])
    assert sorted(b["multiplicity"] for b in point["branches"]) == [1,3]
    for branch in point["branches"]:
        kind = "singlet" if branch["multiplicity"] == 1 else "triplet"
        bands[f"g{g}_{kind}"] = branch["energy"]

for r in rows:
    value = bands[r["observable"]][int(r["power"])]
    delta = value - float(Fraction(r["source"]))
    outcome = "match" if abs(delta) <= float(r["tolerance"]) else "mismatch"
    r.update(actual=value, residual=delta, status=outcome)

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
