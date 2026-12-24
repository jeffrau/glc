import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "46ad883ad8b63f24ae12bd34cbe50905d32cba2f3814b3c8b9d412bf5a39a09e"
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

"""Tables I and II.
Compare the sums, both triplet matrices and the gap through their printed orders.
"""
import json
import math
from decimal import Decimal
from fractions import Fraction as F


PROBES = {"A": (1, 1, 0, 1), "B": (1, 2, 0, 1), "C": (0, 4, 1, 1), "D": (4, 4, 0, 1)}
BULK = "kagome_honeycomb"
# Coefficient labels only. Each pair is the unmodified hopping displacement.
SYMBOL = {(0, 0): "1", (1, 0): "z1", (0, 1): "z2", (-1, 0): "z1*", (0, -1): "z2*",
          (-1, 1): "z1*z2", (1, -1): "z1z2*"}
DELTA = {s: d for d, s in SYMBOL.items()}


def partial_sums(source):
    """One coefficient per printed sum, with both endpoints' rounding intervals."""
    for label, powers in (("I", range(6)), ("II", (0, 2, 3))):
        for name, column in source[label].items():
            model, obs = ("kagome_" + name, "energy") if label == "I" else (BULK, "bond_" + name)
            previous = radius = F(0)
            for n, s in zip(powers, column, strict=True):
                # The early sums terminate exactly, including all of II except B3.
                rounded = n >= 4 or (name == "B" and n == 3)
                half = F(10)**Decimal(s).as_tuple().exponent / 2 if rounded else F(0)
                yield model, obs, n, F(s)-previous, half+radius, name, s, half
                previous, radius = F(s), half


def cells(source):
    for n in (1, 2):
        matrix = source[f"M{n}"]
        if len(matrix) != 9 or any(len(row) != 9 for row in matrix):
            raise ValueError("Incomplete DHF031 triplet matrix")
        for i, row in enumerate(matrix):
            for j, s in enumerate(row):
                terms = {}
                if s != "0":
                    for t in s.split("+"):
                        d = DELTA[t.removeprefix("-")]
                        if d in terms:
                            raise ValueError("Duplicate DHF031 monomial")
                        terms[d] = -1 if t.startswith("-") else 1
                yield n, i, j, s, terms


def matrices(result):
    """Extract Eq. (2) directly from the production real-space coefficient arrays."""
    if result["excitation_flavors"] != [dict(index=i, site_index=i//3, local_level=i%3+1)
                                         for i in range(54)]:
        raise ValueError("Changed DHF031 triplet basis")
    copies = [{} for _ in range(3)]
    for hop in result["hopping"]:
        a, b = hop["a"], hop["b"]
        i, j = a//3, b//3
        dx, dy, dz = hop["delta"]
        xs = hop["coefficients"]
        if (not (0 <= a < 54 and 0 <= b < 54) or dz or len(xs) != 3
                or any(not math.isfinite(x) or not math.isfinite(y) or abs(y) > 2e-13 for x, y in xs)):
            raise ValueError("Invalid DHF031 hopping")
        h0, h1, h2 = (x for x, _ in xs)
        if (i < 9) != (j < 9) or a%3 != b%3:
            if max(map(abs, (h0, h1, h2))) > 2e-13:
                raise ValueError("Unexpected DHF031 intersector hopping")
            continue
        if i >= 9:
            continue
        onsite = int(i == j and dx == dy == 0)
        if abs(h0 - onsite) > 2e-13:
            raise ValueError("Invalid DHF031 zeroth order")
        copy = copies[a%3]
        for n, value in enumerate((h0, 4*h1, 32*h2 - 16*h1 + 20*onsite)):
            if abs(value) > 2e-13:
                cell = copy.setdefault((n, i, j), {})
                if (dx, dy) in cell:
                    raise ValueError("Duplicate DHF031 hopping")
                cell[dx, dy] = value
    for copy in copies:
        if any(not same(copy.get((0, i, i), {}), {(0, 0): 1}) for i in range(9)):
            raise ValueError("Missing DHF031 on-site triplet")
        if copy.keys() != copies[0].keys() or any(not same(copy[k], copies[0][k]) for k in copy):
            raise ValueError("Inconsistent DHF031 triplet polarizations")
    return copies[0]


def same(a, b):
    return a.keys() == b.keys() and all(abs(a[d]-b[d]) <= 2e-13 for d in a)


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
with open("DHF031.json", encoding="utf-8") as stream:
    source = json.load(stream)["data"]
controls = {}
for model, obs, n, ref, radius, name, s, half in partial_sums(source):
    series = "observable_per_cell" if name in PROBES else "energy_per_site"
    raw = data[name]["series"][series]["coefficients"]
    # The Hamiltonian multiplies weak bonds by one power of λ.
    xs = [0] + raw if name in ("B", "C") else raw
    require(abs(math.fsum(xs[:n+1])-float(s)) <= float(half)+2e-13, f"Sum {name} at {n}")
    values[model, obs, n] = math.fsum(xs[:n+1])
primary, other = (matrices(data[name]) for name in ("bands", "full"))
report = []
for n, i, j, printed, terms in cells(source):
    cell = primary.get((n,i,j), {})
    control = other.get((n,i,j), {})
    require(same(cell, control), "Full-basis disagreement")
    # The M2 axis swap is a separate diagnostic. Grade the literal cell below.
    diagnostic = {(y,x): v for (x,y), v in terms.items()} if n == 2 else terms
    require(same(cell, diagnostic), f"Changed M{n} at {i+1},{j+1}")
    report.append(dict(matrix=n, row=i+1, column=j+1, printed=printed,
                       literal=same(cell, terms), swapped=same(cell, diagnostic)))
    if i < j:
        for d in terms:
            key = (BULK, f"M{n}_{i+1}{j+1}_{SYMBOL[d]}", n)
            values[key] = cell.get(d, 0)
            controls[key] = control.get(d, 0)
write_csv("matrices.csv", report)
points = [[0,0], [1/3,2/3], [1/4,1/2], [.31,.13]]
gaps = []
for name in ("bands", "full"):
    for q, band in zip(points, branches(data[name], points), strict=True):
        low = band["branches"][0]
        require(sum(b["multiplicity"] for b in band["branches"]) == 54
                and low["multiplicity"] == (12 if q == [0,0] else 9), "Triplet multiplicity")
        xs = low["energy"]
        if gaps:
            for x, y in zip(gaps[0], xs, strict=True):
                close(x, y, "flat gap")
        gaps.append(xs)
for n, x in enumerate(gaps[0]):
    values[BULK, "gap", n] = x
    controls[BULK, "gap", n] = gaps[len(points)][n]

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
