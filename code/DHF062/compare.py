import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['reference', 'source'])
inventory = {
    "figure.csv": "b6f30169f589f514b1e6ead078f2af8a2b5b6bea31350632fcaed53e38fa5b77",
    "reference.csv": "09384ff36e5ec245477f6ef033a23fdbef78da6567045faa1ff7616d51b2a19f"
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

"""DHF062. Compare both analytical flat-band slopes and every colored line in Fig. S3."""
import json
import math
from fractions import Fraction

import glc

# Γ–M–K–Γ in the reciprocal basis of the 60 degree cell. Each corner appears once.
q = [[i/28, 0] for i in range(14)]
q += [[.5 + i/60, i/30] for i in range(10)]
q += [[i/30, i/60] for i in range(20, -1, -1)]


def energies(record):
    points = glc.Result(record).band_branches(q)
    require(len(points) == len(q), "Missing momentum")
    values = []
    for point in points:
        require(point["known_order"] == 1, "Expected first-order modes")
        e = []
        for b in point["branches"]:
            e0, slope = b["energy"]
            require(abs(e0 - 1) < 1e-11, "Check the unperturbed dimer")
            e.extend([e0 + slope]*b["multiplicity"])
        require(len(e) == 18 and all(map(math.isfinite, e)), "Expected six triplets")
        values.append(sorted(e))
    return values


def degenerate(xs, n):
    require(all(abs(x - xs[i//n*n]) < 1e-10 for i, x in enumerate(xs)), "Degeneracy lost")
    return xs[::n]


def separate(spectrum, zero):
    # Test the unchanged Sz=0 branches one-to-one, including degeneracies at Γ and K.
    rest = list(spectrum)
    red = []
    for e in zero:
        i = min(range(len(rest)), key=lambda j: abs(rest[j]-e))
        require(abs(rest[i]-e) < 1e-10, "Longitudinal energy moved")
        red.append(rest.pop(i))
    return red, degenerate(rest, 2)


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

bands = {key: energies(d) for key, d in data.items()}
values = {}
for label, part, count in [("E", slice(0, 12), 12), ("A", slice(12, 18), 6)]:
    slopes = [(degenerate(row[part], count)[0]-1)/.85 for row in bands["flat"]]
    require(max(slopes)-min(slopes) < 1e-10, "Dispersion on the flat line")
    values["flat", label + "_per_J3", 1] = slopes[0]

series = {"a_red": [degenerate(e, 3) for e in bands["a"]], "c_green": bands["green"]}
for key in ("b", "c"):
    pairs = [separate(e, z) for e, z in zip(bands[key], series["a_red"], strict=True)]
    series[key+"_red"], series[key+"_blue"] = zip(*pairs)

# Compare unordered energies at each momentum. Preserve each drawn branch ID.
records = read_csv("figure.csv")
rows = []
for label, grid in series.items():
    for j, spec in enumerate(grid):
        refs = [r for r in records if r["curve"] == label and int(r["vertex"]) == j]
        require(sorted(int(r["branch"]) for r in refs) == list(range(1, len(spec)+1)), (label, j))
        for r, energy in zip(sorted(refs, key=lambda a: float(a["reference"])), spec, strict=True):
            residual = energy - float(r["reference"])
            units = abs(residual)/float(r["tolerance"])
            rows.append(dict(**r, h=q[j][0], k=q[j][1], actual=energy, residual=residual,
                             units=units, status="match" if units <= 1 else "disputed"))
require(len(rows) == len(records) == 2160, "Fig. S3 coverage changed")
write_csv("curve.csv", rows)

references = read_csv("reference.csv")
assert len(values) == len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
