import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "148d7bcc89e0a6c4fd3ae2502e6b915ee08a6712c2dbe9fdd8e1898b75f7dbee"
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
import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

values = {}
for name in ("square", "tri"):
    energy, gap, chi = data[name]
    for n in range(len(energy)):
        values[name, "E", n] = Fraction(energy[n]) + int(n == 0)
        values[name, "gap", n] = Fraction(gap[n])
        values[name, "chi", n] = chi[n]

for d in (2, 3):
    for lattice in ("line", "square", "tri"):
        name = f"{d}_{lattice}"
        energy = data.get(name+"_E_energy", data[name+"_E_chi"])
        for term, series in [("E", energy), ("chi", data[name+"_chi"]), ("gap", data[name+"_gap"][0])]:
            for n, value in enumerate(series):
                values[name, term, n] = value

results = []
for row in targets:
    actual = values[row["model"], row["observable"], int(row["power"])]
    exact = isinstance(actual, Fraction)
    value = Fraction if exact else float
    delta = actual - value(row["source"])
    status = "match" if abs(delta) <= value(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=str(actual), residual=str(delta), status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
