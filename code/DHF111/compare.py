import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "473dcd19121b82ba0b6f31462094e9655f4a4b62efb4004d046c81eb6e988f2b"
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

from fractions import Fraction
import math
import numpy as np

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)


def real(term):
    vals = np.array(term["coefficients"])
    if np.max(np.abs(vals[:, 1])) > 1e-12:
        raise ValueError("Expected real amplitudes")
    return vals[:, 0]

def hopping(result, n, delta=(0,), a=0, b=0):
    hops = result["hopping"] if isinstance(result, dict) else result
    vector = tuple(delta) + (0,) * (3-len(delta))
    return sum(real(h)[n] for h in hops
               if (h["a"], h["b"], tuple(h["delta"])) == (a, b, vector))

def fit(matrix, samples):
    terms, _, rank, _ = np.linalg.lstsq(matrix, samples, rcond=None)
    if rank != len(matrix[0]) or np.max(np.abs(matrix @ terms - samples)) > 1e-11:
        raise ValueError("Insufficient or inconsistent coupling directions")
    return terms

def diagonal(r, n, harmonic):
    # A pair of spin-one triplets contains each total spin once.
    # Trace at M=0 minus trace at M=1 therefore isolates the singlet.
    frame = r["local_frames"][0]
    spin = {f["index"]: frame["magnetic_number"][f["local_level"]]
            for f in r["excitation_flavors"]}
    pair = r["two_particle"]
    # A hop by two passes the other triplet. The singlet is exchange-even.
    value = 2*hopping(r, n, [2*harmonic])
    for t in pair["interaction"]:
        u = pair["pair_types"][t["row"]]
        if t["row"] == t["column"] and u["relative"][0] == 1 and abs(t["displacement"][0]) == harmonic:
            m = spin[u["a"]] + spin[u["b"]]
            value += ((m == 0) - (m == 1))*real(t)[n]
    return value

def coefficient(model, term, n):
    if term == "pi_gap":
        return sum(real(h)[n]*(-1)**abs(h["delta"][0]) for h in data["gap"]["hopping"]
                   if h["a"] == h["b"] == 0)
    pair = model.startswith("cos ")
    grid, values = [], []
    for x, y, r in data["pair" if pair else "base"]["samples"]:
        grid.append([x**(n-i)*y**i for i in range(n+1)])
        values.append(diagonal(r, n, int(model[-1])) if pair else r[n]/4)
    return fit(grid, values)[int(term.split("^")[-1])]

with open("reference.csv", newline="", encoding="utf-8") as stream:
    references = list(csv.DictReader(stream))

with open("comparison.csv", "w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, [*references[0], "actual", "residual", "status"])
    writer.writeheader()
    for ref in references:
        actual = float(coefficient(ref["model"], ref["observable"], int(ref["power"])))
        delta = actual - float(Fraction(ref["source"]))
        if not math.isfinite(delta):
            raise ValueError("Nonfinite reading")
        status = "match" if abs(delta) <= float(ref["tolerance"]) else "mismatch"
        writer.writerow(dict(ref, actual=actual, residual=delta, status=status))
