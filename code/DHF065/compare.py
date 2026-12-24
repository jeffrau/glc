import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "axial-reference.csv": "cc8c1718f0c30664f1fdfff3498e19b9f47f275efcb66bc020f9e36692cbb567",
    "base-reference.csv": "5e48b0250e086d1e3fce45917dcf2aabc6fd4fd6dd04694cbab7b421b714403c",
    "trigonal-reference.csv": "405cc54c14adf5f37bc8aae959fc857ffae9ce2210b75acb296eeac4ecab6437"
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

with open("result.json") as stream:
    data = json.load(stream)

for part in ("base", "axial", "trigonal"):
    with open(part + "-reference.csv") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    for row in rows:
        axis = row["model"][1:]
        n = int(row["power"])
        occupation = row["observable"] == "occupation"
        direct = occupation and part == "axial" and n <= 10
        model = data[part]["direct" if direct else axis]
        measured = occupation and (direct or part == "base")
        field = "observable_per_site" if measured else "energy_per_site"
        series = model["series"][field]
        values = series["coefficients"]
        if series["known_order"] != len(values) - 1 or n >= len(values):
            raise ValueError("Missing series terms")
        value = values[n]
        if occupation and not measured:
            value *= 1 - n  # Differentiate D times the series in J/D.
        delta = value - float(Fraction(row["source"]))
        status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
        row.update(actual=value, residual=delta, status=status)
    with open(part + "-comparison.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
