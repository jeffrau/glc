import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "df4d5473a5619949d6388a008fe36ab498bda7d2ac9ddac2b90abf4c6080626e"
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

"""First-order pair interactions and the onset of bound-state motion on page 2."""
import json
from fractions import Fraction


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

levels = {s: [] for s in range(3)}
require(len(data) == 3, "Three total momenta")
for point in data:
    require(not point["cutoff_limited"] and point["comparison_cutoff"] > 0, point["q"])
    shell, = point["shells"]
    require(not shell["rejected"] and len(shell["poles"]) == 6, point["q"])
    for s in levels:
        # At these momenta both doublets retain the 2S+1 spin degeneracy.
        group = sorted([p for p in shell["poles"] if p["multiplicity"] == 2*(2*s+1)],
                       key=lambda p: p["energy"][2])
        require(len(group) == 2, (s, point["q"]))
        for pole in group:
            require(pole["status"] == ("bound" if s < 2 else "antibound"), s)
            require(max(pole["leakage"], pole["cutoff_error"]) < 1e-10, s)
        levels[s].append([p["energy"] for p in group])
results = {}
for s, target in enumerate([-1, Fraction(-1, 2), Fraction(1, 2)]):
    pairs = levels[s]
    values = [e[1] for group in pairs for e in group]
    require(max(values)-min(values) < 1e-12, s)
    results[f"S{s}", "linear_interaction", 1] = values[0], target, 1e-12
    for i in range(2):
        # Detect motion of each doublet separately after the quadratic splitting.
        onset = next(n for n in range(4)
                     if max(g[i][n] for g in pairs)-min(g[i][n] for g in pairs) > 1e-10)
        results[f"S{s}", f"dispersion_onset_{i}", 3] = onset, 3, 1e-12

# One onset statement for the bound branches in the singlet and triplet sectors.
onset = min(value for (spin, label, n), (value, _, _) in results.items()
            if spin in ("S0", "S1") and label.startswith("dispersion_onset_"))
results["bound", "first_motion", 3] = onset, 3, 1e-12

for row in references:
    key = row["model"], row["observable"], int(row["power"])
    value, target, tol = results[key]
    require(Fraction(row["source"]) == Fraction(target) and float(row["tolerance"]) == tol, key)
    if tol == 0:
        require(Fraction(value) == Fraction(target), f"Exact coefficient changed at {key}")
values = {key: float(actual) for key, (actual, _, _) in results.items()}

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
