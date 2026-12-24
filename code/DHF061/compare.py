import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "318bffb68ee2ce83d699a940c47178a60c83c6e810d9a3b672e630be27573094"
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


def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Sections II A–B and III A, Figs. 2(d) and 4(a–c).
Check both valence bond crystals, the finite cells and the weak-bond derivative.
"""
import json
import math


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

with open("source.json", encoding="utf-8") as stream:
    metadata = json.load(stream)
orders = metadata["orders"]
require(set(data) == set(orders), "Missing or unexpected calculations")
for model, order in orders.items():
    require(data[model]["computed_order"] == order, f"Wrong order for {model}")

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
energies = {}
for name, result in data.items():
    finite = result["input"]["model"]["dimension"] == 1
    xs = result["series"]["energy_per_cell" if finite else "energy_per_site"]["coefficients"]
    close(xs[0], -0.75*result["blocks_per_cell"] if finite else -.375, "normalization")
    close(xs[1], 0, "first order")
    energies[name] = xs
for name, powers in (("perpendicular", (2,3)), ("triangle", (3,5))):
    for n in powers:
        close(energies[name][n], 0, f"{name} at {n}")
controls = {}
for key in keys:
    model, obs, n = key
    name = model.removeprefix("kagome_")
    values[key] = x = energies[name][n]
    if name.startswith("vbs"):
        size = name[3:]
        right = energies["right"+size][n]
        close(x, right, "alternate cell")
        if size == "36":
            close(x, energies["full36"][n], "full basis")
        # Hellmann–Feynman gives n E_n at order n-1 in the derivative.
        slope = data["slope"+size]["series"]["observable_per_cell"]["coefficients"]
        controls[key] = slope[n-1]/n if n else right
sums = []
with open("DHF061.json", encoding="utf-8") as stream:
    transcription = json.load(stream)
for name, ref in transcription["data"]["sums"].items():
    total = math.fsum(energies[name])
    sums.append(dict(model=name, printed=ref, computed=total, residual=total-float(ref)))
write_csv("sums.csv", sums)

assert len(values) == len(references)

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
