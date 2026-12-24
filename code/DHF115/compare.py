import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "03e19dda6d3c2ca442f591b0648bb30efde49ec96a0072f2e023cd3743fbcef3"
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

def transverse(row, n, mode):
    # Positive first-order forward hopping selects the transverse doublet.
    partners = [a for a in range(3) if abs(hopping(row, 1, [1], a, a)-.25) < 1e-12]
    if len(partners) not in (2, 3):
        raise ValueError("Missing transverse partners")
    if mode == "gap":
        return next(b["energy"][n] for b in row["af"] if b["multiplicity"] == len(partners))
    vector = list(map(int, mode.split()[1]))
    return (2 if any(vector) else 1)*hopping(row, n, vector, partners[0], partners[0])

def coefficient(model, term, n):
    if model == "dimer":
        return data["1D XY"]["energy"][n]
    if model.startswith("ladder"):
        return data[model]["energy"][n]
    if model.startswith("Table"):
        e = data["1D XY" if model == "Table I" else "1D Heisenberg"]["energy"]
        return np.polynomial.polynomial.polyval(float(term.split("=")[1]), e[:n+1])
    if model.endswith("D"):
        if term.startswith("E "):
            xy = data[model+" XY"]["energy"][n]
            iso = data[model+" Heisenberg"]["energy"][n]
            if n == 2:
                return xy/2
            if n == 3:
                return iso
            # XY gives 2A+B and isotropic exchange gives 3A+3B.
            return xy-iso/3 if term.endswith("^4") else 2*iso/3-xy
        return data[model+" XYZ"][term.replace(" ", "")][n]
    dim = {"Eq. 21":1, "Eq. 22":1, "Eq. B1":2, "Eq. 23":2, "Eq. B2":3, "Eqs. 24-25":3}[model]
    mode, power = term.split(" z^")
    samples = [transverse(data[f"{dim}D {name}"], n, mode)
               for name in ("XY", "XXZ", "Heisenberg", "check")]
    return fit([[1, z, z*z] for z in (0, .5, 1, .75)], samples)[int(power)]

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
