import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d51bbcbff562c76229510202009ef54f8ebb7e0448b8631e288a134c600134be"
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

import math, csv, json
from fractions import Fraction

def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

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

"""Eqs. (2)–(7), with J = 1.
Check bulk and finite clusters against both alternate dimerizations and the full basis.
"""
import json
import math


EQUATIONS = {
    2: ("bulk", "energy", 8, 1),
    3: ("bulk", "bond_A", 8, 1),
    4: ("bulk", "bond_B", 6, 0),
    5: ("finite", "energy", 8, 1),
    6: ("bulk", "gap", 7, None),
    7: ("finite", "gap", 7, None),
}


def gamma_gap(name, result):
    order = result["computed_order"]
    band, = branches(result, [[0, 0]])
    levels = band["branches"]
    if (band["q"] != [0, 0] or band["known_order"] != order
            or sum(b["multiplicity"] for b in levels) != 54):
        raise ValueError(f"Incomplete DHF032 Gamma spectrum for {name}")
    for branch in levels:
        xs = branch["energy"]
        if (branch["multiplicity"] < 1 or branch["multiplicity"] % 3 or len(xs) != order+1
                or not all(map(math.isfinite, xs)) or abs(xs[0]-1) > 2e-13):
            raise ValueError(f"Invalid DHF032 triplet branch for {name}")
    # glc orders the formal levels for positive lambda. The lowest
    # orbital doublet separates from the other two triplets at order 3.
    low = levels[0]
    if low["multiplicity"] != 6 or low["splitting_order"] != 3:
        raise ValueError(f"Changed DHF032 lowest triplet doublet for {name}")
    return low["energy"]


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


def read(name, field):
    return data[name]["series"][field]["coefficients"]

energies = {k: read(k, "energy_per_site") for k in data}
gaps = {k: gamma_gap(k, r) for k, r in data.items() if r.get("hopping")}

def agree(main, control, name):
    for n, x in enumerate(control):
        if abs(main[n] - x) > 2e-13*(1+abs(x)):
            raise ValueError(f"DHF032 control disagreement for {name} at {n}")

series = {("kagome_bulk", "bond_" + bond): read("bulk_" + bond, "observable_per_cell")
          for bond in ("A", "B")}
controls = {("kagome_bulk", "bond_A"): read("bulk_A_blue", "observable_per_cell")}
agree(series["kagome_bulk", "bond_A"], controls["kagome_bulk", "bond_A"], "bond A")
for geom in ("bulk", "finite"):
    model = "kagome_" + geom
    energy = energies[geom + "_e"]
    gap = gaps[geom + "_gap"]
    for name, xs in energies.items():
        if name.startswith(geom + "_"):
            agree(energy, xs, name + " energy")
    for suffix in ("_blue", "_full"):
        agree(gap, gaps[geom + suffix], geom + suffix + " gap")
    series[model, "energy"] = energy
    series[model, "gap"] = gap
    controls[model, "energy"] = energies["bulk_A" if geom == "bulk" else "finite_gap"]
    controls[model, "gap"] = gaps[geom + "_blue"]

checks = {}
for key in keys:
    model, obs, n = key
    values[key] = series[model, obs][n]
    other = controls.get((model, obs), [])
    if n < len(other):
        checks[key] = other[n]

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
