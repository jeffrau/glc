import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "c82bd87521888810d68d05602e05a9f2b598282815bf7e0bc7fdc97fde4f099d"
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

"""Tetrahedral chain and alternating spin-one chain.
Eq. (1) p. 1, Eq. (6) p. 3 and Eq. (9) pp. 3–4.
"""
import json
from fractions import Fraction



def harmonics(hops, order):
    """Sum each cosine orbit. Check reversal and all three triplet projections."""
    orbits = {}
    seen = set()
    for h in hops:
        a, b = h["a"], h["b"]
        x, y, z = h["delta"]
        key = a, x, y, z
        require(a == b and a in range(3) and key not in seen, "Triplet basis")
        seen.add(key)
        for real, imag in h["coefficients"]:
            close(imag, 0, "Imaginary hopping")
        line = vector([v[0] for v in h["coefficients"]], order, "Triplet")
        require(y == z == 0, 'chain axis')
        orbit = abs(x), 0, 0
        group = orbits.setdefault(orbit, [])
        if group:
            for v, w in zip(line, group[0]):
                close(v, w, "Symmetry copies")
        group.append(line)
    require((0, 0, 0) in orbits, "On-site gap")
    result = {}
    for (x, y, z), group in orbits.items():
        mult = 2**sum(bool(i) for i in (x, y, z))
        require(len(group) == 3*mult, "Orbit size")
        result[x, y, z] = [mult*v for v in group[0]]
    return result


def series(r, n):
    require(r["computed_order"] == n, "Order")
    lines = harmonics(r["hopping"], n)
    result = {f"cos {k}": lines[k, 0, 0] for k in range(n+1)}
    result["energy"] = vector(r["series"]["energy_per_cell"]["coefficients"], n, "Energy")
    return result


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

primary, control = series(data[0], 7), series(data[1], 4)
checks, values = [], {}
for key, line in primary.items():
    for n, x in enumerate(line):
        if n <= 4 and key in control:
            y = control[key][n]
            close(x, y, "Edge-spin mapping")
            checks.append(dict(channel=key, power=n, spin_one=x, four_spins=y, residual=x-y))
        if n == 1 and key in ("energy", "cos 0") or key != "energy" and n < int(key[-1]):
            close(x, 0, "Absent order")
        else:
            values["chain", key, n] = x
write_csv("edge-check.csv", checks)

references = read_csv("reference.csv")
assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
