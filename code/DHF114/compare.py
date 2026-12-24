import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "951f2f46be99697428d422ea367dae0c5fdf627cc977aee46037f7adda20753a"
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

r = data["series"]
pair = r["two_particle"]
flavors = {}
for f in r["excitation_flavors"]:
    i = f["site_index"]
    flavors[f["index"]] = i, r["local_frames"][i]["magnetic_number"][f["local_level"]]

def position(t):
    a, m = flavors[t["a"]]
    b, l = flavors[t["b"]]
    u, v, _ = t["relative"]
    return (a, u-v+b-a, u+v), m+l

# Use a vertical dimer at the origin. The physical third neighbor lies
# two spacings away perpendicular to its axis. Check isolation explicitly.
positions = list(map(position, pair["pair_types"]))
for t in pair["interaction"]:
    start, _ = positions[t["column"]]
    end, _ = positions[t["row"]]
    if start == (0, 2, 0) and (start != end or any(t["displacement"])):
        if np.max(np.abs(real(t))) > 1e-12:
            raise ValueError("Third-neighbor pair mixes with another configuration")

def coefficient(model, term, n):
    if model == "dimer":
        if term == "energy":
            return energy(r)[n]/2
        return hopping(r, n) + (data.get("field", 0) if n == 0 else 0)
    if model in ("Eq10", "Sigma"):
        index = 2 if model == "Sigma" else int(term.startswith("pi/3"))
        poles = data["poles"][index]["shells"][0]["poles"]
        triplets = [p["energy"] for p in poles if p["multiplicity"] == 3 and p["status"] == "bound"]
        if len(triplets) != 4:
            raise ValueError("Missing spin-one branches")
        # The two p states split from the s states at degree two.
        low, high = sorted(sorted(triplets, key=lambda e: e[2])[2:],
                           key=lambda e: e[5 if index == 2 else 4])
        if index == 2:
            return high[n] - low[n]
        return (low if term.endswith("py") else high)[n]
    label, spin = (term, 2) if model == "diagonal" else (model, int(term[-1]))
    distance = {"1n": 1, "3n": 2}[label]
    value = 0.
    for t in pair["interaction"]:
        pos, m = positions[t["row"]]
        if t["row"] == t["column"] and not any(t["displacement"]) and pos == (0, distance, 0):
            value += ((m == spin) - (m == spin+1))*real(t)[n]
    return value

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
