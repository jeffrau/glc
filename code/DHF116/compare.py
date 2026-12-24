import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "1a3f743eb63b667a9a4515b002eaf3409ad634126e90926bbc40c105a60b77ef"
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

def energy(result, unit="cell"):
    return result["series"]["energy_per_" + unit]["coefficients"]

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

def coefficient(model, term, n):
    if model == "dimer":
        return data["1D kappa=0"]["energy"][0]
    grid, values = [], []
    for k in (0, .5, .75, 1):
        row = data[f"{model} kappa={k}"]
        grid.append([1, k*k, k**4])
        values.append(row["energy"][n] if term.startswith("E ") else
                      hopping(row, n, list(map(int, term.split()[1]))))
    return fit(grid, values)[int(term[-1])//2]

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
