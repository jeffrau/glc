import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "7bea28fb2fb3c9dab7bc225ec794b11c9f1715efe7424abbe3d9046b53b673e4"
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

"""Tetrahedral magnet with six independent exchanges.
Eq. (1) pp. 1–2 and Appendix A, Eq. (A1) p. 5.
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
        orbit = max(abs(x), abs(y)), min(abs(x), abs(y)), abs(z)
        if orbit == (2, 1, 0) and x*y*(abs(x)-abs(y)) < 0:
            orbit = 1, 2, 0  # Quarter turn symmetry need not imply reflection.
        group = orbits.setdefault(orbit, [])
        if group:
            for v, w in zip(line, group[0]):
                close(v, w, "Symmetry copies")
        group.append(line)
    require((0, 0, 0) in orbits, "On-site gap")
    result = {}
    for (x, y, z), group in orbits.items():
        mult = 2**sum(bool(i) for i in (x, y, z))
        if {x, y} == {1, 2} and z == 0:
            require(len(group) == 12, "Rotated copies")
        else:
            if len(group) != 3*mult*(2 if x != y else 1):
                for line in group:  # Absent sparse entries represent zero.
                    for v in line:
                        close(v, 0, "Incomplete orbit")
        result[x, y, z] = [mult*v for v in group[0]]
    if (2, 1, 0) in result or (1, 2, 0) in result:
        # Average for the cosine coefficient, difference for the missing sine products.
        plus, minus = result[2, 1, 0], result.pop((1, 2, 0))
        result[2, 1, 0] = [(a+b)/2 for a, b in zip(plus, minus)]
        result[1, 2, 0] = [(a-b)/2 for a, b in zip(plus, minus)]
    return result


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

samples = {}
for js, h in data[:-1]:
    key = "".join(str(i+1) for i, j in enumerate(js) if j)
    samples[key] = harmonics(h, 2)
js, h = data[-1]
require(len(samples) == 21 and js == [.5, 1, -.5, .25, -.25, .75], "Coupling grid")
direct = harmonics(h, 2)
keys = set(direct).union(*samples.values())
expected = {(r["model"], r["observable"], int(r["power"])) for r in references}
values, checks = {}, []
for k in sorted(keys):
    label = "t%d%d%d"%k
    rows = {s: table.get(k, [0]*3) for s, table in samples.items()}
    vals = {"0": rows["1"][0]}
    for i in "123456":
        vals[i], vals[i+i] = rows[i][1:]
    for s, line in rows.items():
        close(line[0], vals["0"], "Unperturbed level")
        if len(s) == 2:
            i, j = s
            close(line[1], vals[i]+vals[j], "Linear superposition")
            vals[s] = line[2]-vals[i+i]-vals[j+j]
    fit = [vals["0"], 0, 0]
    for s, v in vals.items():
        n = 0 if s == "0" else len(s)
        key = label, "j"+s, n
        if key == ("t120", "j34", 2):
            close(v, 2/27, "Two paths through the intermediate ring")
        elif key in expected:
            if key == ("t210", "j34", 2):
                close(v, -1/27, "Cosine projection of the two paths")
            values[key] = v
        else:
            close(v, 0, "Unlisted term")
        if n:
            fit[n] += v*js[int(s[0])-1]*(js[int(s[1])-1] if n == 2 else 1)
    for n, x in enumerate(direct.get(k, [0]*3)):
        close(x, fit[n], "Withheld couplings")
        checks.append(dict(harmonic=label, power=n, direct=x, recovered=fit[n]))
write_csv('control.csv', checks)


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
