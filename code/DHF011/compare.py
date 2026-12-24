import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "reference.csv": "4daa8b952270c64b5767ba131f184e24f3a32192e91e12f99df09b24d48861b0"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or not all(v and v.strip() for v in row.values()) for row in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items()
                         if k not in {"source", "reference", "value", "printed", "integer", "factor"})
                  for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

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

"""Table I.
Invert Eq. (3) at four momenta and check the full-basis control.
"""
import json
import math


GAMMAS = ("0", "0.4", "0.5")
ROWS = (("c(0,0)", 2), ("c(1,0)", 1), ("c(1,0)", 2), ("c(1,1)", 2), ("c(2,0)", 2))
POINTS = [[0, 0], [.5, .5], [.5, 0], [.25, .25]]


def triplet_coefficients(result):
    bands = branches(result, POINTS)
    triplet = []
    for band, q in zip(bands, POINTS, strict=True):
        # The second singlet joins the reference triplet at gamma=1/2.
        # Keep the entire multiplet in glc and use the native degeneracy label.
        (e,) = [b["energy"] for b in band["branches"] if b["multiplicity"] == 3]
        if (band["q"][:2] != q or band["known_order"] != 2 or len(e) != 3
                or not all(map(math.isfinite, e)) or abs(e[0]-1) > 1e-12):
            raise ValueError("Unexpected DHF011 triplet series")
        triplet.append(e)
    zero, neel, stripe, quarter = triplet
    if max(abs(zero[1]+neel[1]), abs(stripe[1]), abs(quarter[1])) > 1e-12:
        raise ValueError("DHF011 first-order dispersion fails Eq. (3)")
    # Invert the paper's Eq. (3) at the four momenta above. At second order
    # the four rows are A+B+C+D, A-B+C+D, A-C+D and A-D, respectively.
    u = (zero[2]+neel[2])/2
    return ((u+stripe[2]+2*quarter[2])/4, zero[1], (zero[2]-neel[2])/2,
            (u-stripe[2])/2, (u+stripe[2]-2*quarter[2])/4)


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
controls = {}
for g in GAMMAS:
    model = f"cavo_{g}"
    for (label, n), x, y in zip(ROWS, triplet_coefficients(data[model]),
                                triplet_coefficients(data[model+"_full"]), strict=True):
        values[model, label, n] = x
        controls[model, label, n] = y

require(all(abs(v-controls[k]) < 2e-12 for k,v in values.items()), "Reduced and full cells differ")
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
