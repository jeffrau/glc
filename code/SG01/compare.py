import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "caaa29385be0bc8a678ceac721d0fc09e3a77771bc277317bf4547749a4112ca"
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


def key(row):
    return (row['model'], row['observable'], int(row['power']))

import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))
import math
from itertools import product

response, pairs = data
weights = {"++++": 1, "-+++": 4, "--++": 4, "-++-": 2, "---+": 4, "----": 1}
values = {}

def multiply(a,b):
    return [math.fsum(a[k]*b[n-k] for k in range(n+1)) for n in range(len(a))]

local = {}
sums = [[] for _ in range(5)]
for tile, count in weights.items():
    probes = response[tile]
    assert len(probes) == 41
    onsite = probes["0,0"]
    local[tile] = onsite[::2]
    for key, joint in probes.items():
        # Curvature of the joint probe contains two equal on-site contributions.
        chi = onsite if key=="0,0" else [v/2-onsite[n] for n,v in enumerate(joint)]
        chi = chi+[0]*(9-len(chi))
        for n,x in enumerate(multiply(chi,chi)[::2]):
            sums[n].append(count*x/16)
for n,s in enumerate(sums):
    values["square","chi_SG",n] = math.fsum(s)
powers = {s:[1,0,0,0,0] for s in weights}
for k in range(1,101):
    for s in weights:
        powers[s] = multiply(powers[s],local[s])
    for n in range(5):
        v = math.fsum(weights[s]*powers[s][n] for s in weights)/16
        values[f"m{k}","local",n] = v

def orbit(links):
    # Products of signs round each square determine which of the plaquettes are frustrated.
    def flux(x, y):
        k = 3*y+x
        edges = [k, 3*((y+1) % 3)+x, 9+k, 9+3*y+(x+1) % 3]
        return "-" if sum(links[i] == "-" for i in edges) % 2 else "+"

    pattern = {(x, y): flux(x, y) for y in range(3) for x in range(3)}
    images = set()
    for dx, dy, a, b, swap in product(range(3), range(3), (1, -1), (1, -1), (False, True)):
        images.add("".join(pattern[(a*(y if swap else x)+dx) % 3, (b*(x if swap else y)+dy) % 3]
                           for x, y in pattern))
    return "".join(pattern.values()), images


seen = set()
sums = [[] for _ in range(6)]
for links, rows in pairs.items():
    pattern, images = orbit(links)
    assert not seen.intersection(images) and len(rows)==1629
    seen.update(images)
    for pair in rows:
        # The self-correlation is exactly one. All other series start at J or later.
        a = [x for x,y in pair["coefficients"]]+[0]
        for n,x in enumerate(multiply(a,a)[::2]):
            sums[n].append(len(images)*x/(256*9))
assert len(seen)==256
for n,v in enumerate(sums):
    values["square","S0",n] = math.fsum(v)

results = []
for row in targets:
    key = row["model"], row["observable"], int(row["power"])
    actual = values[key]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
