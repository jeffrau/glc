import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "487c92a460dd4745aad90296edbee85986ec5fce925f22ababd219c962059a73"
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

"""Pyrochlore spin ice."""
import json
import math
from fractions import Fraction



def residue(data, state, pins, rows):
    # With a gap pins*h to the reversed state, E6 = -sum |K3|²/(pins*h) + O(1).
    samples = []
    for n in (6, 10, 14):
        h = Fraction(1, 10**n)
        e = list(map(Fraction, data[f"{state}_{h}"]))
        require(len(e) == 7 and e[1] == 0, "Missing sixth order or unexpected linear term")
        r = -pins*h*e[6]
        samples.append((h, r))
        rows.append(dict(state=state, h=float(h), pins=pins, E2=float(e[2]), E3=float(e[3]),
                         E6=float(e[6]), negative_gap_times_E6=float(r)))

    # Two successive linear intercepts test convergence as the field tends to zero.
    (a, x), (b, y), (c, z) = samples
    early = (a*y-b*x)/(a-b)
    late = (b*z-c*y)/(b-c)
    require(abs(late-early) < Fraction(1, 10**10) and abs(late-z) < Fraction(1, 10**10), "Unstable residue")
    return late


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

e = list(map(Fraction, data["uniform_0"]))
require(len(data) == 8 and e == list(map(Fraction, data["kagome_0"])), "Ice patterns split too soon")
require(e[0] == -3 and len(e) == 4, "Expected six ice tetrahedra")
# Grades use the field-free energy per tetrahedron relative to its Ising value.
values = {("ice", "shift_per_tetrahedron", n): float(e[n]/6) for n in (1, 2, 3)}
for row in references:
    if row["observable"] == "shift_per_tetrahedron":
        require(e[int(row["power"])] == 6*Fraction(row["source"]), "Exact energy mismatch")
rows = []
zero = residue(data, "uniform", 6, rows)
active = residue(data, "kagome", 6, rows)
require(abs(zero) < Fraction(1, 10**12) and active > 0, "Unexpected ice pole")
values["ice", "abs_Jring", 3] = math.sqrt(active/2)  # Two alternating hexagons per cell.
write_csv("residues.csv", rows)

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
