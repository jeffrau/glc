import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "2748b783863e44c7173979e91a6ab18882d3b3aeb937a84e219ab716fc1b18a4"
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

import math
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)

values = {}
def collect(name, group, order):
    for n in range(order+1):
        entries = [complex(*s[n]) for s in group if len(s) == order+1]
        if len(entries) != len(group) or not all(abs(z-entries[0].real) < 2e-12 for z in entries):
            raise ValueError(f"Inconsistent or missing directions in {name}")
        values[name,n] = math.fsum(z.real for z in entries)/len(entries)

one = result["one"]
onsite, diagonal = [], []
for h in one["hopping"]:
    if h["a"] != h["b"]:
        continue
    delta = tuple(h["delta"])
    if not any(delta):
        onsite.append(h["coefficients"])
    if delta in [(0,1,0),(0,-1,0),(1,0,0),(-1,0,0)]:
        diagonal.append(h["coefficients"])
if len(onsite) != 2 or len(diagonal) != 4*len(onsite) or one["computed_order"] != 17:
    raise ValueError("Incomplete one-triplon series")
collect("mu0", onsite, one["computed_order"])
collect("t2", diagonal, one["computed_order"])
values["mu0",0] += 0.25  # Undo the shift of a single polarized triplet.
result = result["pair"]
# Figure 1, distances in dimer units relative to the vertical dimer.
# Opposite orientations are related by a quarter turn.
names = {(1,0): "V1", (1,1): "V2", (2,0): "V3", (0,2): "V3prime",
         (2,1): "V4", (2,2): "V5", (3,0): "V6", (3,1): "V7",
         (1,3): "V7prime", (3,2): "V8"}
multiplicity = dict(zip(names.values(), [4,4,2,2,8,4,4,4,4,8]))
pairs = result["two_particle"]
order = result["computed_order"]
if order != 15 or pairs["gauge"] != "PCAT":
    raise ValueError("Check the pair order and transformation")

interactions = {name: [] for name in names.values()}
seen = set()
diagonals = []
for h in pairs["interaction"]:
    if h["row"] != h["column"] or any(h["displacement"]):
        continue
    if h["row"] in seen:
        raise ValueError("Repeated diagonal")
    seen.add(h["row"])
    diagonals.append(h["coefficients"])
    p = pairs["pair_types"][h["row"]]
    u, v, _ = p["relative"]
    x, y = abs(u-v+p["b"]-p["a"]), abs(u+v)
    if p["a"] == 1:
        x, y = y, x
    if p["a"] != p["b"]:
        x, y = max(x,y), min(x,y)
    if (x, y) in names:
        interactions[names[x,y]].append(h["coefficients"])

for name, group in interactions.items():
    if len(group) != multiplicity[name]:
        raise ValueError(f"Incomplete set for {name}")
    collect(name, group, order)

with open("reference.csv", newline="") as f:
    references = list(csv.DictReader(f))
out = []
for row in references:
    coefficient = values[row["observable"], int(row["power"])]
    difference = coefficient - float(Fraction(row["source"]))
    status = "match" if abs(difference) <= float(row["tolerance"]) else "mismatch"
    out.append(dict(row, actual=coefficient, residual=difference, status=status))
# Trace of the irreducible pair interaction per cell, including any
# diagonal elements outside Fig. 1. Test the completeness statement in Sec. II A.
for n in range(1, min(order,10)+1):
    ref = sum(Fraction(r["source"])*multiplicity[r["observable"]] for r in references
              if r["observable"] in multiplicity and int(r["power"]) == n)
    value = math.fsum(s[n][0] for s in diagonals)
    if n == 10:
        listed = math.fsum(s[n][0] for group in interactions.values() for s in group)
        out.append(dict(model="orthogonal_dimers", observable="listed", power=n, source=str(ref),
                        tolerance="2e-12", role="derived", actual=listed, residual=listed-float(ref),
                        status="match" if abs(listed-float(ref)) <= 2e-12 else "mismatch"))
    out.append(dict(model="orthogonal_dimers", observable="trace", power=n, source=str(ref),
                    tolerance="2e-12", role="derived", actual=value, residual=value-float(ref),
                    status="match" if abs(value-float(ref)) <= 2e-12 else "mismatch"))
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=out[0])
    writer.writeheader()
    writer.writerows(out)
