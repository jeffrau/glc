import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "printed.csv": "728025092ff2836f80228f265d8c10fa939269852b12f5677f1ae696146c8108",
    "reference.csv": "dee160c68b303d61df25fc8859712c67d8ff654524a06d198d0d6ca108a80a73"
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

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Uniform and alternating spin ladders with inequivalent triplons.
Eq. (19), Eqs. (66) and (75), Tables VI and VII on pp. 27–28.
"""
import json
from math import cos, fsum, pi



from math import fsum
def channels(table, orders, errors):
    """Fourier coefficients of the trace and squared band separation (Eq. 75)."""
    out = {}
    for key, x in table.items():
        model, term, n = key
        if term == "energy" or model == "y=1":
            out[key] = x, errors[key]
    y = "y=1.2"
    u = {}
    for n in range(orders[1]+1):
        for d in range(n+1):
            if d%2:
                k = y, "eo t"+str(d), n
                pair = 2*table[k], 2*errors[k]
            else:
                a, b = [(y, part+" t"+str(d), n) for part in ("ee", "oo")]
                err = errors[a]+errors[b]
                out[y, "trace"+str(d), n] = table[a]+table[b], err
                pair = table[a]-table[b], err
            u[n,d] = u[n,-d] = pair
    for n in range(orders[1]+1):
        for d in range(0,n+1,2):
            # Even distances use A−D and odd distances use 2B. Include ±d.
            s, err = [], []
            for j in range(n+1):
                for r in range(-j,j+1):
                    if (n-j,d-r) in u:
                        x, dx = u[j,r]
                        z, dz = u[n-j,d-r]
                        s.append(x*z)
                        err.append(abs(x)*dz+abs(z)*dx+dx*dz)
            out[y, "split"+str(d), n] = fsum(s), fsum(err)+2e-13
    return out


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

require(len(data) == 8, "Six energies and two hopping series")
values = {}
for j, r in enumerate(data[:6]):
    model = f"y={1+j/10:g}"
    order = 17 if j == 0 else 16
    cell = 1 if j == 0 else 2
    require(r["computed_order"] == order and r["blocks_per_cell"] == cell, "Energy order and cell")
    energy = vector(r["series"]["energy_per_cell"]["coefficients"], order, "Energy")
    for n, x in enumerate(energy):
        values[model, "energy", n] = x/cell
orders = [13, 13]
for cell, r in enumerate(data[6:], 1):
    order = orders[cell-1]
    model = "y=1" if cell == 1 else "y=1.2"
    require(r["computed_order"] == order and r["blocks_per_cell"] == cell, "Hopping order and cell")
    energy = vector(r["series"]["energy_per_cell"]["coefficients"], order, "Energy")
    for n, x in enumerate(energy):
        close(x/cell, values[model, "energy", n], "Energy in excited-state run", 1e-10)
    flavors = {f["index"]: (f["site_index"], f["local_level"]) for f in r["excitation_flavors"]}
    require(sorted(flavors.values()) == [(i, j) for i in range(cell) for j in (1, 2, 3)], "Triplet labels")
    seen = set()
    for h in r["hopping"]:
        a, i = flavors[h["a"]]
        b, j = flavors[h["b"]]
        x, y, z = h["delta"]
        require(y == z == 0, "Ladder dimension")
        delta = cell*x+b-a
        d = abs(delta)
        xs = vector([v[0] for v in h["coefficients"]], order, "Hopping")
        for v, w in h["coefficients"]:
            close(w, 0, "Real hoppings")
        if i != j:
            for v in xs:
                close(v, 0, "Triplet mixing")
            continue
        seen.add((a, i, delta))
        channel = "" if cell == 1 else "eo " if d%2 else "ee " if a == 0 else "oo "
        for n, v in enumerate(xs):
            if n < d:
                close(v, 0, "Hopping range")
                continue
            idx = model, channel+"t"+str(d), n
            close(v, values.setdefault(idx, v), "Triplet components and reflections", 1e-10)
    require(seen == {(a, i, d) for a in range(cell) for i in (1, 2, 3)
                     for d in range(-order, order+1)}, "All triplets and distances")
printed = read_csv("printed.csv")
paper = {key(r): float(r["source"]) for r in printed}
errors = {key(r): float(r["tolerance"]) for r in printed}
assert paper.keys() == values.keys()
targets = channels(paper, orders, errors)
observed = channels(values, orders, errors)
comparisons = []
for row in references:
    k = key(row)
    source, tol = targets.pop(k)
    assert source == float(row["source"]) and tol == float(row["tolerance"])
    x = observed.pop(k)[0]
    delta = x-source
    status = "match" if abs(delta) <= tol else "mismatch"
    comparisons.append(dict(row, actual=x, residual=delta, status=status))
assert not observed and not targets
write_csv("comparison.csv", comparisons)
